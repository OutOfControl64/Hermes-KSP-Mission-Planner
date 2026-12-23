"""Views of the result area: 3D trajectory, legs, departure, flybys and arrival (sub-tabs of the Trajectory tab), the
n-body page of the Report tab, the Progress tab and the runs list of the Runs drawer.

One module per view; ``common`` holds the pieces they share.
"""

from hermes.gui.views.body_scene import ArrivalView, BodySceneView, DepartureView, FlybyView
from hermes.gui.views.common import (MOUSE_HINT, DelayEdit, ViewControls, figure_canvas, log_view,
                                     open_path, plot_placeholder, remember_split)
from hermes.gui.views.history import HistoryView
from hermes.gui.views.legs import LegsView
from hermes.gui.views.nbody import NbodyView
from hermes.gui.views.progress import ProgressView
from hermes.gui.views.trajectory import TrajectoryPage, TrajectoryView

__all__ = ["ArrivalView", "BodySceneView", "DelayEdit", "DepartureView", "FlybyView", "HistoryView", "LegsView", "MOUSE_HINT",
           "NbodyView", "ProgressView", "TrajectoryPage", "TrajectoryView", "ViewControls", "figure_canvas",
           "log_view", "open_path", "plot_placeholder", "remember_split"]
