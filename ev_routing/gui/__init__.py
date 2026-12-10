from importlib import import_module

_GUI_EXPORTS = {
    "RoutingWindow",
    "_point_along_path",
    "_route_segment_path",
    "_visible_performance_points",
    "main",
}


def __getattr__(name: str):
    if name not in _GUI_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(".gui", __name__), name)
