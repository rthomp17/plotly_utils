"""
Example script demonstrating mesh and point cloud visualization with multiple camera angles.

This script loads teapot.obj using trimesh, converts it to both mesh and point cloud formats,
and displays them in side-by-side subplots from three different camera angles.
"""

import numpy as np
import sys
import os
import trimesh

# Add the src directory to the path so we can import our modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from plotly.subplots import make_subplots
import plotly.graph_objects as go

def load_teapot_data(obj_path):
    """
    Load teapot.obj as both mesh and point cloud data.
    
    Args:
        obj_path: Path to the teapot.obj file
        
    Returns:
        Tuple of (vertices, faces, point_cloud)
    """

    mesh = trimesh.load(obj_path)
    vertices = mesh.vertices
    faces = mesh.faces
    point_cloud, _ = trimesh.sample.sample_surface(mesh, 2000)
    return vertices, faces, point_cloud


def make_sphere_pointcloud(radius: float, num_points: int):
    """
    Generate a point cloud from a sphere.
    
    Args:
        radius: Radius of the sphere
        num_points: Number of points to sample
        
    Returns:
        Point cloud as Nx3 numpy array
    """
    phi = np.linspace(0, 2 * np.pi, num_points)
    theta = np.linspace(0, np.pi, num_points)
    
    x = radius * np.outer(np.cos(phi), np.sin(theta))
    y = radius * np.outer(np.sin(phi), np.sin(theta))
    z = radius * np.outer(np.ones_like(phi), np.cos(theta))
    
    return np.column_stack((x.flatten(), y.flatten(), z.flatten()))

"""
Three different camera configurations for viewing.

"""
cameras = [
    # Front view
    {
        "eye": {"x": 2.5, "y": 0, "z": 0.5},
        "up": {"x": 0, "y": 0, "z": 1},
        "center": {"x": 0, "y": 0, "z": 0}
    },
    # Side view
    {
        "eye": {"x": 0, "y": 2.5, "z": 0.5},
        "up": {"x": 0, "y": 0, "z": 1},
        "center": {"x": 0, "y": 0, "z": 0}
    },
    # Diagonal view
    {
        "eye": {"x": 1.8, "y": 1.8, "z": 1.2},
        "up": {"x": 0, "y": 0, "z": 1},
        "center": {"x": 0, "y": 0, "z": 0}
    }
]

subplot_titles = [
    "Mesh - Front View", "Point Cloud - Front View",
    "Mesh - Side View", "Point Cloud - Side View", 
    "Mesh - Diagonal View", "Point Cloud - Diagonal View"
]
    
obj_path = os.path.join(os.path.dirname(__file__), 'teapot.obj')
vertices, faces, point_cloud = load_teapot_data(obj_path)

pcd_plots = {"front_view": {"teapot": point_cloud, "sphere1": make_sphere_pointcloud(1, .5, .5) }, 
             "side_view": {"teapot": point_cloud,  "sphere2": make_sphere_pointcloud(1, .25, .25)}, 
             "diagonal_view": {"teapot": point_cloud, "sphere3": make_sphere_pointcloud(1, .75, .75)}}

custom_markers = {"teapot": {"size": 5, "color": point_cloud[:, 2], "colorscale": "Plotly3"},
                  "sphere1": {"size": 3, "color": point_cloud[:, 0], "colorscale": "Viridis"},
                  "sphere2": {"size": 3, "color": point_cloud[:, 1], "colorscale": "Viridis"},
                  "sphere3": {"size": 3, "color": point_cloud[:, 2], "colorscale": "Viridis"}}

def main():
    """
    Main function to create and display the visualization.
    """
    print("Loading teapot data and creating visualizations...")
    
    # Create the subplot figure
    fig = pcd_subplots(
        1, 3, pcd_plots,
        ["front_view", "side_view", "diagonal_view"],
        subplot_titles,
        markers=None,
        camera_views=cameras,
    )

    # Show the figure
    fig.show()


if __name__ == "__main__":
    main()