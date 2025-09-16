"""
Point cloud animation example using teapot.obj.

This script loads a point cloud from teapot.obj, generates frames of it rotating 
around the z-axis, and saves those frames as a video using the show_pcds_video_animation_plotly function.
"""

import numpy as np
from numpy.typing import NDArray
import os
import sys
import trimesh

# Add the src directory to the path so we can import our modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from pointclouds.animation import (
    video_pcd_animation,
    html_pcd_animation,
)

def load_teapot_point_cloud(obj_path, num_points=2000):
    """
    Load teapot.obj and convert it to a point cloud.
    
    Args:
        obj_path: Path to the teapot.obj file
        num_points: Number of points to sample from the mesh
        
    Returns:
        Point cloud as Nx3 numpy array
    """

    mesh = trimesh.load(obj_path)
    point_cloud, _ = trimesh.sample.sample_surface(mesh, num_points)
    # # Normalize the point cloud to fit in [-0.1, 0.1] range as expected by the animation function
    # point_cloud = point_cloud - np.mean(point_cloud, axis=0)
    # scale = np.max(np.abs(point_cloud))
    # point_cloud = point_cloud / scale * 0.08  # Scale to fit in the expected range
    
    return point_cloud


def rotate_point_cloud_z(points: NDArray, angle_degrees: float) -> NDArray:
    """
    Rotate point cloud around the z-axis.
    """
    angle_rad = np.radians(angle_degrees)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    # Rotation matrix around z-axis
    rotation_matrix = np.array([
        [cos_a, -sin_a, 0],
        [sin_a,  cos_a, 0],
        [0,      0,     1]
    ])
    
    return points @ rotation_matrix.T

def generate_rotation_frames(
    point_cloud: NDArray,
    num_frames: int = 36,
    full_rotation_degrees: float = 360.0,
    name: str = "teapot"
) -> list[dict[str, NDArray]]:
    """
    Generate frames of a point cloud rotating around the z-axis.
    """
    frames = []
    
    for frame in range(num_frames):
        angle = (frame / num_frames) * full_rotation_degrees
        rotated_pcd = rotate_point_cloud_z(point_cloud, angle)
        frames.append({name: rotated_pcd})
    
    return frames

def create_rotating_teapot_animation():
    """
    Create a rotating teapot animation and save it as a video.
    """
    # Load the teapot point cloud
    obj_path = os.path.join(os.path.dirname(__file__), 'teapot.obj')
    print("Loading teapot point cloud...")
    teapot_pcd = load_teapot_point_cloud(obj_path, num_points=1500)
    
    # Generate rotation frames
    print("Generating rotation frames...")
    num_frames = 36
    rotation_frames = generate_rotation_frames(
        teapot_pcd, 
        num_frames=num_frames, 
        full_rotation_degrees=360.0,
        name="teapot"
    )
    
    # Create step names for each frame
    step_names = [f"Rotation: {i * 10} degrees" for i in range(num_frames)]

    # Output file name
    output_file = os.path.join(os.path.dirname(__file__), 'teapot_rotation_animation')
    
    print("Creating video animation...")

    # Use the show_pcds_video_animation_plotly function
    video_pcd_animation(
        frame_data=rotation_frames,
        frame_display_names=step_names, 
        file_name=output_file,
        save_format="gif"
    )
    print(f"Animation saved as: {output_file}.gif")
        
    
        
    # Fallback: create an HTML animation instead
    print("Creating HTML animation...")
    create_html_animation(rotation_frames, step_names, output_file)


def create_html_animation(rotation_frames, step_names, output_file):
    """
    Create an HTML-based animation as fallback when video creation fails.
    """
    from pointclouds.animation import animate_point_clouds
    
    # Create animated figure
    fig = html_pcd_animation(
        frame_data=rotation_frames,
        duration=200,  # 200ms per frame
        transition_duration=100,
        title="Rotating Teapot Point Cloud"
    )
    
    # Update layout for better visualization
    fig.update_layout(
        scene=dict(
            aspectmode='cube',
            xaxis=dict(range=[-0.1, 0.1], visible=False),
            yaxis=dict(range=[-0.1, 0.1], visible=False),
            zaxis=dict(range=[-0.1, 0.1], visible=False),
            aspectratio=dict(x=1, y=1, z=0.95),
            camera=dict(eye=dict(x=1.25, y=0., z=0.))
        ),
        width=800,
        height=600
    )
    
    # Save as HTML
    html_path = f"{output_file}_animation.html"
    fig.write_html(html_path)
    print(f"HTML animation saved as: {html_path}")
    
    return fig

def main():
    """
    Main function to create the teapot rotation animation.
    """
    print("Creating rotating teapot point cloud animation...")
    create_rotating_teapot_animation()
    print("Animation creation complete!")

if __name__ == "__main__":
    main()