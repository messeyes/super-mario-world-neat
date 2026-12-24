from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DashboardTypography:
    title_scale: int = 3
    heading_scale: int = 2
    label_scale: int = 2
    value_scale: int = 2
    annotation_scale: int = 2
    footer_scale: int = 2
    legend_scale: int = 2
    row_height: int = 17
    text_step: int = 16
    title_y: int = 12
    content_y: int = 40
    panel_width: int = 640


DEFAULT_TYPOGRAPHY = DashboardTypography()
DASHBOARD_PANEL_WIDTH = DEFAULT_TYPOGRAPHY.panel_width
