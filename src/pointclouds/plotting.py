"""
Plotting utilities for point cloud and mesh visualization using Plotly.

This module provides functions for visualizing point clouds and meshes in 3D using Plotly,
including single plots, grid layouts, and interactive features.
"""

import copy
from typing import Dict, List, Optional
import numpy as np
from numpy.typing import NDArray
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from ..common.color import GOOD_3D_COLORSCALES

def show_pcds(
    pcds: Dict[str, NDArray],
    center: bool = False,
    axis_visible: bool = True,
    colors: Optional[Dict[str, str]] = None,
    show_legend = True,
    markers = None,
    camera = None,
    colorscales = GOOD_3D_COLORSCALES,
    show = False,
):
    """
    Display multiple point clouds in a single 3D plot.
    
    Args:
        pcds: Dictionary mapping names to Nx3 point cloud arrays
        center: Whether to center all point clouds at origin
        axis_visible: Whether to show coordinate axes
        colors: Optional color mapping for each point cloud
        show_legend: Whether to display legend
        markers: Custom marker configurations
        camera: Camera configuration
        colorscales: Available colorscales for automatic coloring
        show: Whether to display the plot immediately
    
    Returns:
        Plotly Figure object
    """
    if center:
        tmp = np.concatenate(list(pcds.values()), axis=0)
        m = np.mean(tmp, axis=0)
        pcds = copy.deepcopy(pcds)
        for k in pcds.keys():
            pcds[k] = pcds[k] - m[None]

    tmp = np.concatenate(list(pcds.values()), axis=0)
    lmin = np.min(tmp)
    lmax = np.max(tmp)

    data = []
    for idx, key in enumerate(pcds.keys()):
        v = pcds[key]
        if colors is not None:
            colorscale = colors[key]
        else:
            colorscale = colorscales[idx % len(colorscales)]

        if markers is not None:
            marker = markers[key] | {"color":v[:, 2], "colorscale": colorscale}
        else:
            marker={"size": 5,
                    "color": v[:, 2],
                    "colorscale": colorscale,
                        }

        pl = go.Scatter3d(
            x=v[:, 0],
            y=v[:, 1],
            z=v[:, 2],
            marker=marker,
            mode="markers",
            name=key,
        )
        data.append(pl)

    layout = {
        "xaxis": {"visible": axis_visible, "range": [lmin, lmax]},
        "yaxis": {"visible": axis_visible, "range": [lmin, lmax]},
        "zaxis": {"visible": axis_visible, "range": [lmin, lmax]},
        "aspectratio": {"x": 1, "y": 1, "z": 1},
    }
    fig = go.Figure(data=data)
    if camera is None:
        camera = fig.layout.scene.camera
        camera.up =  dict(x=0, y=1, z=0)
        camera.eye = dict(x=6.28, y=0, z=1)
    fig.update_layout(scene=layout, scene_camera=camera, showlegend=show_legend)
    if show:
        fig.show()
    return fig



def show_meshes_plotly(
    vertices: Dict[str, NDArray],
    faces: Dict[str, NDArray],
    center: bool = False,
    axis_visible: bool = True,
    camera: Optional[Dict[str, Dict[str, float]]] = None,
    show_legend: bool = True,
    show: bool = True,
    pcds = None,
    colorscales = GOOD_3D_COLORSCALES,
):
    """
    Display 3D meshes with optional point clouds overlay.
    
    Args:
        vertices: Dictionary mapping names to Nx3 vertex arrays
        faces: Dictionary mapping names to Mx3 face index arrays
        center: Whether to center all meshes at origin
        axis_visible: Whether to show coordinate axes
        camera: Camera configuration
        show_legend: Whether to display legend
        show: Whether to display the plot immediately
        pcds: Optional point clouds to overlay
        colorscales: Available colorscales for mesh coloring
    
    Returns:
        Plotly Figure object
    """
    if center:
        tmp = np.concatenate(list(vertices.values()), axis=0)
        m = np.mean(tmp, axis=0)
        vertices = copy.deepcopy(vertices)
        for k in vertices.keys():
            vertices[k] = vertices[k] - m[None]

    tmp = np.concatenate(list(vertices.values()), axis=0)
    lmin = np.min(tmp)
    lmax = np.max(tmp)

    data = []
    for idx, key in enumerate(vertices.keys()):
        v = vertices[key]
        f = faces[key]
        colorscale = colorscales[idx % len(colorscales)]
        mesh = go.Mesh3d(
            x=v[:, 0],
            y=v[:, 1],
            z=v[:, 2],
            i=f[:, 0],
            j=f[:, 1],
            k=f[:, 2],
            colorscale=colorscale,
            intensity=v[:, 2],
            showscale=False,
        )
        data.append(mesh)

    if pcds is not None:
        for idx, key in enumerate(pcds.keys()):
            v = pcds[key]
            pl = go.Scatter3d(
                x=v[:, 0],
                y=v[:, 1],
                z=v[:, 2],
                mode="markers",
                name=key,
            )
            data.append(pl)

    layout = {  "xaxis": {"visible": axis_visible, "range": [lmin, lmax]},
        "yaxis": {"visible": axis_visible, "range": [lmin, lmax]},
        "zaxis": {"visible": axis_visible, "range": [lmin, lmax]},
        "aspectratio": {"x": 1, "y": 1, "z": 1},}
    
    fig = go.Figure(data=data)
    if camera is None:
        camera = fig.layout.scene.camera
        camera.up =  dict(x=0, y=0, z=1)
        camera.eye = dict(x=1.6, y=.6, z=.8)
    fig.update_layout(scene=layout, scene_camera=camera, showlegend=show_legend)

    fig.update_xaxes(showgrid=axis_visible)
    fig.update_yaxes(showgrid=axis_visible)
    fig.update_layout(scene=layout, showlegend=show_legend, width=600, height=600)
    if show:
        fig.show()

    return fig

def pcd_subplots(
    rows,
    cols,
    pcls: Dict[str, Dict[str, NDArray]],
    names: List[str],
    subplot_titles = List[str],
    markers=None,
    camera_views: Optional[List[Dict[str, dict]]] = None,
    save_image: bool = False,
    save_path: str = None,
    show = False,
):
    """
    Display multiple point clouds in a grid layout.
    
    Args:
        rows: Number of rows in the grid
        cols: Number of columns in the grid
        pcls: Nested dictionary of point cloud data
        names: Names for subplots. Not displayed - see subplot_titles
        subplot_titles: Displayed titles for each subplot
        markers: Custom marker configurations, dict with pcd name as key and marker config as value
        camera_views: Camera configurations for each subplot
        save_image: Whether to save the plot as image
        save_path: Path to save the image
        show: Whether to display the plot immediately
    
    Returns:
        Plotly FigureWidget object
    """
    fig = make_subplots(
        rows=rows,
        cols=cols,
        specs=[[{"type": "scatter3d"} for i in range(cols)] for j in range(rows)],
        horizontal_spacing = 0.00,
        vertical_spacing = 0.00,
        subplot_titles=subplot_titles,
    )
    layout = {}
    axis_visible = True

    for row in range(rows):
        for col in range(cols):
            name = names[row * cols + col]

            tmp = np.concatenate(list(pcls[name].values()), axis=0)
            epsilon = .005
            lmin = np.min(tmp) - epsilon
            lmax = np.max(tmp) + epsilon

            for pcl_name in pcls[name].keys():
                if markers is not None:
                    marker = markers[name][pcl_name] | {'color': np.ones_like(pcls[name][pcl_name][:, 2]) * .5,}
                else:
                    marker={
                            "size": 5,
                            "color": pcls[name][pcl_name][:, 2],
                            "colorscale": 'viridis',
                        }
                fig.add_trace(
                    go.Scatter3d(
                        x=pcls[name][pcl_name][:, 0],
                        y=pcls[name][pcl_name][:, 1],
                        z=pcls[name][pcl_name][:, 2],
                        marker=marker,
                        mode="markers",
                        name=pcl_name,
                    ),
                    row=row + 1,
                    col=col + 1,
                )

            layout = layout | {
                "xaxis": {"visible": axis_visible, "range": [lmin, lmax]},
                "yaxis": {"visible": axis_visible, "range": [lmin, lmax]},
                "zaxis": {"visible": axis_visible, "range": [lmin, lmax]},
                "aspectratio": {"x": 1, "y": 1, "z": 1},}
            plot_index = row * cols + col + 1 if row * cols + col > 0 else ''
            eval(f"fig.layout.scene{plot_index}.xaxis").update({"visible": axis_visible, "range": [lmin, lmax]})
            eval(f"fig.layout.scene{plot_index}.yaxis").update({"visible": axis_visible, "range": [lmin, lmax]})
            eval(f"fig.layout.scene{plot_index}.zaxis").update({"visible": axis_visible, "range": [lmin, lmax]})
            fig.layout[f"title_text{plot_index}"] = subplot_titles[row*cols + col]
            eval(f"fig.layout.scene{plot_index}").update({'aspectmode': "data"})

    fig.update_annotations(font_size=25)
    fw = go.FigureWidget(fig)

    if camera_views is not None:
        all_cameras = [
            eval(f"fw.layout.scene{i}.camera") for i in range(1, rows * cols + 1, 1)
        ]
        with fw.batch_update():
            for i in range(len(all_cameras)):
                camera = all_cameras[i]
                camera.up = camera_views[i]["up"]  # dict(x=0, y=1, z=0)
                camera.eye = camera_views[i]["eye"]  # dict(x=2.5, y=1.75, z=1)
                camera.center = camera_views[i]["center"]

    fw.update_layout(scene=layout, height=1000, width=1000)

    if save_image:
        fw.write_image(save_path)

    if show:
        fw.show()
    return fw



def show_mesh_grid_plotly(
    rows,
    cols,
    vertices: Dict[str, NDArray],
    faces: Dict[str, NDArray],
    names: List[str],
    subplot_titles = List[str],
    camera_views: Optional[List[Dict[str, dict]]] = None,
    colorscales: Optional[List[Dict[str, dict]]] = None,
    save_image: bool = False,
    save_path: bool = False,
    pcds=None,
    show = False,
):
    """
    Display multiple meshes in a grid layout with optional point cloud overlays.
    
    Args:
        rows: Number of rows in the grid
        cols: Number of columns in the grid
        vertices: Dictionary mapping names to vertex arrays
        faces: Dictionary mapping names to face index arrays
        names: List of names for each subplot
        subplot_titles: Titles for each subplot
        camera_views: Camera configurations for each subplot
        colorscales: Color scales for mesh visualization
        save_image: Whether to save the plot as image
        save_path: Path to save the image
        pcds: Optional point clouds to overlay
        show: Whether to display the plot immediately
    
    Returns:
        Plotly FigureWidget object
    """
    fig = make_subplots(
        rows=rows,
        cols=cols,
        specs=[[{"type": "scatter3d"} for i in range(cols)] for j in range(rows)],
        horizontal_spacing = 0.00,
        vertical_spacing = 0.00,
        subplot_titles=subplot_titles,
    )
    layout = {}
    axis_visible = False

    for row in range(rows):
        for col in range(cols):
            name = names[row * cols + col]

            tmp = np.concatenate(list(vertices[name].values()), axis=0)
            epsilon = .005
            lmin = np.min(tmp) - epsilon
            lmax = np.max(tmp) + epsilon

            for idx, key in enumerate(vertices[name].keys()):
                v = vertices[name][key]
                f = faces[name][key]
                colorscale = colorscales[idx % len(colorscales)]
                mesh = go.Mesh3d(
                    x=v[:, 0],
                    y=v[:, 1],
                    z=v[:, 2],
                    i=f[:, 0],
                    j=f[:, 1],
                    k=f[:, 2],
                    colorscale=colorscale,
                    intensity=v[:, 2],
                    showscale=False,
                )
                fig.add_trace(mesh, row=row + 1, col=col + 1)

            if name in pcds.keys():
                for pcd_name in pcds[name].keys():
                    v = pcds[name][pcd_name]
                    fig.add_trace(go.Scatter3d(
                        x=v[:, 0],
                        y=v[:, 1],
                        z=v[:, 2],
                        mode="markers",
                        name=pcd_name,
                        marker=dict(size=5, color='red'),
                    ), row=row + 1, col=col + 1)

            layout = layout | {
                "xaxis": {"visible": axis_visible, "range": [lmin, lmax]},
                "yaxis": {"visible": axis_visible, "range": [lmin, lmax]},
                "zaxis": {"visible": axis_visible, "range": [lmin, lmax]},
                "aspectratio": {"x": 1, "y": 1, "z": 1},}
            plot_index = row * cols + col + 1 if row * cols + col > 0 else ''

            eval(f"fig.layout.scene{plot_index}.xaxis").update({"visible": axis_visible, "range": [lmin, lmax]})
            eval(f"fig.layout.scene{plot_index}.yaxis").update({"visible": axis_visible, "range": [lmin, lmax]})
            eval(f"fig.layout.scene{plot_index}.zaxis").update({"visible": axis_visible, "range": [lmin, lmax]})
            #fig.layout[f"title_text{plot_index}"] = subplot_titles[row*cols + col]
            #eval(f"fig.layout.scene{plot_index}").update({'aspectmode': "data"})

    fig.update_annotations(font_size=25)
    fw = go.FigureWidget(fig)

    if camera_views is not None:
        all_cameras = [
            eval(f"fw.layout.scene{i}.camera") if i < 1 else eval(f"fw.layout.scene.camera") for i in range(1, rows * cols + 1, 1)
        ]
        with fw.batch_update():
            for i in range(len(all_cameras)):
                camera = all_cameras[i]
                camera.up = camera_views[i]["up"]  # dict(x=0, y=1, z=0)
                camera.eye = camera_views[i]["eye"]  # dict(x=2.5, y=1.75, z=1)
                camera.center = camera_views[i]["center"]

    fw.update_layout(scene=layout, height=1000, width=1000)

    if save_image:
        fw.write_image(save_path)

    fw.show()
    return fw

