"""Smooth rendering of measured SPH particles without a second fluid simulation.

A single persistent worker thread reconstructs at most one latest appearance
mesh in the background, and the scene node is only swapped when a new mesh
actually arrives. No per-frame process fork or stale frame queue can stall the
simulation or the native OpenGL viewer.
"""
from __future__ import annotations

import threading
import time

import numpy as np


def reconstruct_surface(points: np.ndarray, radius: float):
    """Reconstruct an appearance mesh; never alter particles or fluid volume."""
    import pysplashsurf

    if not len(points):
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int32), np.empty((0, 3))
    pts = np.ascontiguousarray(points, dtype=np.float32)
    last_exc: Exception | None = None
    for cube_size, iso in ((0.8, 0.6), (0.78, 0.58), (0.83, 0.62)):
        try:
            data, _ = pysplashsurf.reconstruction_pipeline(
                pts, particle_radius=radius,
                smoothing_length=2., cube_size=cube_size, iso_surface_threshold=iso,
                mesh_smoothing_weights=True, mesh_smoothing_iters=8,
                normals_smoothing_iters=5, mesh_cleanup=True, compute_normals=True,
                multi_threading=False,
            )
            return (data.mesh.vertices.copy(), data.mesh.triangles.copy(),
                    data.point_attributes["normals"].copy())
        except RuntimeError as exc:
            last_exc = exc
            if "marching cubes" not in str(exc).lower():
                raise
    assert last_exc is not None
    raise last_exc


def _reconstruct_job(connection, sequence, points, radius):
    try:
        started = time.perf_counter()
        arrays = reconstruct_surface(points, radius)
        connection.send((sequence, arrays, time.perf_counter() - started, None))
    except (BrokenPipeError, ConnectionResetError, EOFError):
        # The viewer may close or explicitly reset while this disposable job
        # finishes. A disconnected render consumer is not a physics failure.
        pass
    except Exception as exc:
        try:
            connection.send((sequence, None, 0., f"{type(exc).__name__}: {exc}"))
        except (BrokenPipeError, ConnectionResetError, EOFError):
            pass
    finally:
        connection.close()


class LiquidSurfaceRenderer:
    """Scene-local adapter using Genesis's normal reconstructed-mesh draw path."""

    def __init__(self, scene, liquid, *, asynchronous=True):
        self.scene, self.liquid = scene, liquid
        self.context = scene.visualizer.context
        self.original_update = self.context.update_sph
        self._cond = threading.Condition()
        self._pending_job = None
        self._ready_result = None
        self._in_flight = False
        self._stop = False
        self.pending_sequence = None
        self.sequence = 0
        self.applied_sequence = -1
        self.last_points = None
        self.last_mesh = None
        self._node = None
        self.reconstruction_seconds = 0.
        self.closed = False
        self.asynchronous = asynchronous
        self._last_start_time = 0.0
        self._min_interval_s = 0.10 if asynchronous else 0.0
        self._worker = threading.Thread(target=self._worker_loop, name="fluid-surface", daemon=True)
        self._worker.start()
        # Override this scene's SPH upload only, without modifying the installed
        # engine or its global functions.
        self.context.update_sph = self.update

    def _build_render_mesh(self, arrays):
        vertices, faces, normals = arrays
        if len(vertices) == 0 or len(faces) == 0:
            return None
        import trimesh
        import genesis.utils.mesh as mesh_utils
        from genesis.ext import pyrender

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_normals=normals, process=False)
        mesh.visual = mesh_utils.surface_uvs_to_trimesh_visual(self.liquid.surface, n_verts=len(vertices))
        return pyrender.Mesh.from_trimesh(mesh, smooth=True, envs=0)

    def _worker_loop(self):
        while True:
            with self._cond:
                while self._pending_job is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                sequence, points, radius = self._pending_job
                self._pending_job = None
                self._in_flight = True
            render_mesh = None
            error = None
            elapsed = 0.0
            try:
                started = time.perf_counter()
                arrays = reconstruct_surface(points, radius)
                render_mesh = self._build_render_mesh(arrays)
                elapsed = time.perf_counter() - started
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            with self._cond:
                if not self._stop and sequence == self.pending_sequence:
                    self._ready_result = (sequence, render_mesh, elapsed, error)
                self._in_flight = False
                self._cond.notify_all()

    def _clear_node(self):
        node = self._node
        if node is None:
            return
        self._node = None
        try:
            self.context.remove_node_seg(node)
        except Exception:
            pass
        try:
            self.context.remove_node(node)
        except Exception:
            pass

    def _set_node(self, render_mesh):
        self._clear_node()
        if render_mesh is None:
            return
        self._node = self.context.add_node(render_mesh)
        self.context.create_node_seg(self.liquid.idx, self._node)

    def _start(self, points):
        snapshot = points.copy()
        radius = float(self.scene.sph_solver.particle_radius)
        with self._cond:
            self.sequence += 1
            self.pending_sequence = self.sequence
            self._pending_job = (self.sequence, snapshot, radius)
            self._ready_result = None
            self._cond.notify_all()
        self.last_points = snapshot
        self._last_start_time = time.monotonic()

    def _receive(self, wait=0.):
        deadline = time.monotonic() + wait if wait > 0. else 0.
        with self._cond:
            if self._ready_result is None and wait > 0.:
                while (
                    self._ready_result is None
                    and (self._in_flight or self._pending_job is not None)
                    and not self._stop
                ):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.:
                        raise RuntimeError("Liquid surface reconstruction timed out")
                    self._cond.wait(remaining)
            result = self._ready_result
            self._ready_result = None
        if result is None:
            return
        sequence, render_mesh, elapsed, error = result
        if error:
            if self.asynchronous and self.last_mesh is not None:
                return
            raise RuntimeError("Liquid surface reconstruction failed: " + error)
        if sequence != self.pending_sequence or sequence <= self.applied_sequence:
            return
        self.applied_sequence = sequence
        self.reconstruction_seconds = elapsed
        self.last_mesh = render_mesh
        self._set_node(render_mesh)

    def update(self):
        if self.closed:
            return
        solver = self.scene.sph_solver
        if len(solver.entities) != 1 or list(self.context.rendered_envs_idx) != [0]:
            raise RuntimeError("The wine surface renderer requires one liquid and one environment")
        self._receive()
        with self._cond:
            busy = self._in_flight or self._pending_job is not None or self._ready_result is not None
        need_initial = self.last_mesh is None and self.last_points is None
        due = need_initial or (time.monotonic() - self._last_start_time >= self._min_interval_s)
        if self.asynchronous and not need_initial and (busy or not due):
            if self._node is None and self.last_mesh is not None:
                self._set_node(self.last_mesh)
            return

        from genesis.utils.misc import qd_to_numpy

        positions = qd_to_numpy(solver.particles_render.pos)
        active = qd_to_numpy(solver.particles_render.active).astype(bool, copy=False)
        start, end = self.liquid.particle_start, self.liquid.particle_end
        points = np.ascontiguousarray(positions[start:end, 0][active[start:end, 0]])
        if len(points) == 0:
            self.last_mesh = None
            self._clear_node()
            self.last_points = points.copy()
            self._last_start_time = time.monotonic()
            return
        need_initial = self.last_mesh is None
        changed = self.last_points is None or len(points) != len(self.last_points)
        if not changed:
            if self.asynchronous:
                changed = float(np.max(np.abs(points - self.last_points))) > 1.5e-4
            else:
                changed = not np.array_equal(points, self.last_points)
        if (need_initial and self._pending_job is None) or (not busy and changed and due):
            self._start(points)
        if need_initial or not self.asynchronous:
            # Initial build has no previous fluid frame. Later uploads are
            # asynchronous; the motor/physics thread never waits for old jobs.
            self._receive(wait=30.)
        elif self._node is None and self.last_mesh is not None:
            self._set_node(self.last_mesh)

    def close(self):
        self.closed = True
        self.context.update_sph = self.original_update
        self.reset()
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._worker.is_alive() and threading.current_thread() is not self._worker:
            self._worker.join(timeout=1.0)

    def reset(self):
        """Discard a pending image when the physics scene is explicitly reset."""
        with self._cond:
            self.sequence += 1
            self.pending_sequence = None
            self._pending_job = None
            self._ready_result = None
        self.last_points = self.last_mesh = None
        self._last_start_time = 0.0
        self._clear_node()
