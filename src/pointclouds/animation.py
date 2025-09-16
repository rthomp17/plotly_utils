"""
Animation utilities for point cloud visualization.

This module provides functions for creating animated visualizations of point clouds
over time, including camera movements and point cloud transformations.
"""

from typing import Dict, List, Optional, Union
import numpy as np
from numpy.typing import NDArray
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
import moviepy as mpy
from plotly.tools import FigureFactory as ff

def plotly_fig2array(fig):
    """Convert plotly figure to numpy array for video frames."""
    import io
    import PIL.Image
    img_bytes = fig.to_image(format="png")
    img = PIL.Image.open(io.BytesIO(img_bytes))
    return np.array(img)

def interpolate_camera_path(
    start_camera: Dict[str, Dict[str, float]],
    end_camera: Dict[str, Dict[str, float]],
    num_frames: int
) -> List[Dict[str, Dict[str, float]]]:
    """
    Interpolate camera positions between start and end positions.
    
    Args:
        start_camera: Starting camera configuration
        end_camera: Ending camera configuration
        num_frames: Number of interpolation frames
    
    Returns:
        List of camera configurations for each frame
    """
    cameras = []
    
    for i in range(num_frames):
        t = i / (num_frames - 1) if num_frames > 1 else 0
        
        camera = {}
        for key in start_camera:
            if isinstance(start_camera[key], dict):
                camera[key] = {}
                for subkey in start_camera[key]:
                    start_val = start_camera[key][subkey]
                    end_val = end_camera[key][subkey]
                    camera[key][subkey] = start_val + t * (end_val - start_val)
            else:
                start_val = start_camera[key]
                end_val = end_camera[key]
                camera[key] = start_val + t * (end_val - start_val)
        
        cameras.append(camera)
    
    return cameras

def html_pcd_animation(
    frame_data: Dict[int, Dict[str, NDArray]],
    duration: int = 500,
    transition_duration: int = 300,
    title: str = "PCD Animation",
    show: bool = False,
) -> go.Figure:
    """
    Create an animated visualization of point clouds over multiple frames.
    
    Args:
        frame_data: Dictionary mapping frame numbers to point cloud data
        duration: Duration of each frame in milliseconds
        transition_duration: Duration of transitions between frames
        title: Title for the animation
    
    Returns:
        Animated Plotly figure
    """
    # Placeholder implementation - can be expanded based on specific animation needs
    fig = go.Figure()
    
    # Add frames for animation
    frames = []
    for frame_num, pcds in frame_data.items():
        frame_traces = []
        for name, pcd in pcds.items():
            trace = go.Scatter3d(
                x=pcd[:, 0],
                y=pcd[:, 1], 
                z=pcd[:, 2],
                mode='markers',
                name=name,
                marker=dict(size=5)
            )
            frame_traces.append(trace)
        
        frames.append(go.Frame(data=frame_traces, name=str(frame_num)))
    
    fig.frames = frames
    
    # Add initial frame
    first_frame = list(frame_data.keys())[0]
    for name, pcd in frame_data[first_frame].items():
        fig.add_trace(go.Scatter3d(
            x=pcd[:, 0],
            y=pcd[:, 1],
            z=pcd[:, 2],
            mode='markers',
            name=name,
            marker=dict(size=5)
        ))
    
    # Add animation controls
    fig.update_layout(
        title=title,
        updatemenus=[{
            "buttons": [
                {
                    "args": [None, {"frame": {"duration": duration, "redraw": True},
                                  "fromcurrent": True, "transition": {"duration": transition_duration}}],
                    "label": "Play",
                    "method": "animate"
                },
                {
                    "args": [[None], {"frame": {"duration": 0, "redraw": True},
                                    "mode": "immediate", "transition": {"duration": 0}}],
                    "label": "Pause", 
                    "method": "animate"
                }
            ],
            "direction": "left",
            "pad": {"r": 10, "t": 87},
            "showactive": False,
            "type": "buttons",
            "x": 0.1,
            "xanchor": "right",
            "y": 0,
            "yanchor": "top"
        }]
    )
    
    if show:
        fig.show()
    return fig


def video_pcd_animation(
    frame_data: List[Dict[str, NDArray]],
    frame_display_names: List[str],
    file_name: str,
    markers: Optional[Dict[str, Dict[str, float]]] = None,
    camera = dict(
    eye=dict(x=1.25, y=0., z=0.)),
    save_format: str = "gif",
):
    
    traces_per_frame = []
    for i, frame in enumerate(frame_data):
        traces_per_frame.append([])
        for name, pcd in frame.items():
            traces_per_frame[-1].append(go.Scatter3d(
                x=pcd[:, 0],
                y=pcd[:, 1],
                z=pcd[:, 2],
                mode='markers',
                name=f"{name}, Frame {i}",
                marker=dict(size=5) if markers is None else markers[name]
            ))

    fig = go.Figure()

    fig.layout.scene.update(dict(aspectmode='cube', 
                    xaxis = dict(range = [-.1,.1], visible=False),
                    yaxis = dict(range = [-.1,.1], visible=False),
                    zaxis = dict(range = [-.1,.1], visible=False),
                      aspectratio=dict(x=1, y=1, z=0.95)))


    fig.update_layout(scene_camera=camera)

    def make_frame(t):
        # z = f(2*np.pi*t/2)
        i = int(t * len(frame_data))

        for j, frame in enumerate(frame_data):
            for name, _ in frame.items():
                fig.update_traces(
                    visible=False, selector=dict(name=f"{name}, Frame {j}")
                )

        for name, _ in frame_data[i].items():
            fig.update_traces(
                visible=True, selector=dict(name=f"{name}, Frame {i}")
            )  # These are the updates that usually are performed within Plotly go.Frame definition
        if frame_display_names is not None:
            fig.update_layout(title=frame_display_names[i])
        return plotly_fig2array(fig)
    
    animation = mpy.VideoClip(make_frame, duration=1)
    if save_format == "gif":
        animation.write_gif(f"{file_name}.gif", fps=20)
    elif save_format == "mp4":
        animation.write_videofile(f"{file_name}.mp4", fps=20)
    else:
        raise ValueError(f"Invalid save format: {save_format}")

def show_pcds_slider_animation_plotly(
    moving_pcl_name: str,
    moving_pcl_frames: NDArray,
    static_pcls: Dict[str, NDArray],
    step_names: List[str],
):
    fig = go.Figure()
    fig.layout.scene.update(dict(aspectmode='cube', 
                    xaxis = dict(range = [-.1,.1], visible=False),
                    yaxis = dict(range = [-.1,.1], visible=False),
                    zaxis = dict(range = [-.1,.1], visible=False),
                      aspectratio=dict(x=1, y=1, z=0.95)))

    camera = dict(
        eye=dict(x=1.25, y=0., z=0.))

    fig.update_layout(scene_camera=camera)

    # Add traces, one for each slider step
    for t, moving_pcl_frame in enumerate(moving_pcl_frames):
        for part in moving_pcl_frame.keys():
            fig.add_trace(
                go.Scatter3d(
                    visible=False,
                    x=moving_pcl_frame[part][:, 0],
                    y=moving_pcl_frame[part][:, 1],
                    z=moving_pcl_frame[part][:, 2],
                    marker={
                        "size": 5,
                        "color": moving_pcl_frame[part][:, 2],
                        "colorscale": "viridis",
                    },
                    mode="markers",
                    opacity=1.0,
                    name=f"Source {part}, Step {t}",
                ),
            )

    for static_name in static_pcls.keys():
        fig.add_trace(
            go.Scatter3d(
                x=static_pcls[static_name][:, 0],
                y=static_pcls[static_name][:, 1],
                z=static_pcls[static_name][:, 2],
                marker={
                    "size": 5,
                    "color": static_pcls[static_name][:, 2],
                    "colorscale": "plotly3",
                },
                mode="markers",
                opacity=1.0,
                name=static_name,
            ),
        )

    fig.data[0].visible = True

    # Create and add slider
    steps = []
    for i in range(len(fig.data) - 1):
        step = dict(
            method="update",
            args=[
                {
                    "visible": [False] * (len(moving_pcl_frames))
                    + [True] * len(static_pcls.keys())
                },
                {"title": step_names[i]},
            ],
        )
        step["args"][0]["visible"][i] = True  # Toggle i'th trace to "visible"
        steps.append(step)

    sliders = [
        dict(active=10, currentvalue={"prefix": "Step: "}, pad={"t": 50}, steps=steps)
    ]

    fig.update_layout(sliders=sliders)
    # fig.show()
    return fig


def generate_slider_viz(
    warp, static_pcls, tf_pcl, generate_animation=False, experiment_id=None
):
    best_idx = np.argmin(warp.cost_history[-1])
    # print(f"best_idx: {best_idx}")
    # print(f"best_cost: {np.min(combined_warp.cost_history[-1])}")
    # print(f"best_tranform: {combined_warp.transform_history[0, best_idx]}")
    best_transform_history = []
    best_transforms = []
    step_names = []

    tf2_history = []
    for transform, cost in zip(warp.transform_history, warp.cost_history):
        best_trans = transform[best_idx]
        best_transforms.append(transform_pcd(tf_pcl, best_trans.astype(float)))
        step_names.append(f"COST: {cost[best_idx]}")

    if generate_animation:
        show_pcds_video_animation_plotly(
            moving_pcl_name="Source",
            moving_pcl_frames=best_transform_history,
            static_pcls=static_pcls,
            step_names=step_names,
            file_name=experiment_id,
        )

    # source_downsampled_means = np.mean(np.unique(utils.trunc(source_downsampled), axis=0), axis=0)
    # source_downsampled = source_downsampled - source_downsampled_means[None]

    slider_fig = show_pcds_slider_animation_plotly(
        moving_pcl_name="Source",
        moving_pcl_frames=best_transforms,
        static_pcls=static_pcls,
        step_names=step_names,
    )
    return slider_fig