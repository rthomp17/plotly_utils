import os
from typing import Optional, Dict, Tuple
import numpy as np
from numpy.typing import NDArray
import mitsuba as mi
import plotly.graph_objects as go
import plotly.express as px

"""
This file contains code for rendering RGB point clouds using Mitsuba rather than plotly, which can produce cleaner, 
more professional-looking renders for some purposes. See the Mitsuba documentation for more information on configuration
options---this is just a wrapper that makes it easier to use with the rest of this package.
"""

class XMLTemplates:
    HEAD = """
<scene version="0.6.0">
    <integrator type="path">
        <integer name="maxDepth" value="-1"/>
    </integrator>
    <sensor type="perspective">
        <float name="farClip" value="100"/>
        <float name="nearClip" value="0.1"/>
        <transform name="toWorld">
            <lookat origin="3,3,3" target="0,0,0" up="0,0,1"/>
        </transform>
        <float name="fov" value="25"/>
        <sampler type="independent">
            <integer name="sampleCount" value="256"/>
        </sampler>
        <film type="hdrfilm">
            <integer name="width" value="1920"/>
            <integer name="height" value="1080"/>
            <rfilter type="gaussian"/>
        </film>
    </sensor>
    
    <bsdf type="roughplastic" id="surfaceMaterial">
        <string name="distribution" value="ggx"/>
        <float name="alpha" value="0.05"/>
        <float name="intIOR" value="1.46"/>
        <rgb name="diffuseReflectance" value="1,1,1"/> <!-- default 0.5 -->
    </bsdf>
"""
    BALL_SEGMENT = """
    <shape type="sphere">
        <float name="radius" value="0.015"/>
        <transform name="toWorld">
            <translate x="{}" y="{}" z="{}"/>
        </transform>
        <bsdf type="diffuse">
            <rgb name="reflectance" value="{},{},{}"/>
        </bsdf>
    </shape>
"""

    BIG_BALL_SEGMENT = """
    <shape type="sphere">
        <float name="radius" value="0.02"/>
        <transform name="toWorld">
            <translate x="{}" y="{}" z="{}"/>
        </transform>
        <bsdf type="diffuse">
            <rgb name="reflectance" value="{},{},{}"/>
        </bsdf>
    </shape>
"""
    TAIL = """
    <shape type="rectangle">
        <ref name="bsdf" id="surfaceMaterial"/>
        <transform name="toWorld">
            <scale x="10" y="10" z="1"/>
            <translate x="0" y="0" z="-0.5"/>
        </transform>
    </shape>
    
    <shape type="rectangle">
        <transform name="toWorld">
            <scale x="10" y="10" z="1"/>
            <lookat origin="-4,4,20" target="0,0,0" up="0,0,1"/>
        </transform>
        <emitter type="area">
            <rgb name="radiance" value="6,6,6"/>
        </emitter>
    </shape>
</scene>
"""

"""
An external renderer for generating images of point clouds
"""
class MitsubaPointCloudRenderer:
    POINTS_PER_OBJECT = 2048
    XML_HEAD = XMLTemplates.HEAD
    XML_BALL_SEGMENT = XMLTemplates.BALL_SEGMENT
    XML_BIG_BALL_SEGMENT = XMLTemplates.BIG_BALL_SEGMENT
    XML_TAIL = XMLTemplates.TAIL

    def __init__(self, file_path, output_path=None, translation=None, rotation=None):
        self.file_path = file_path
        self.folder, full_filename = os.path.split(file_path)
        self.folder = self.folder or '.'
        self.filename, _ = os.path.splitext(full_filename)
        self.output_path = output_path or self.folder
        self.translation = translation if translation is not None else np.array([0.0, 0.0, 0.0])
        self.rotation = rotation if rotation is not None else np.array([0.0, 0.0, 0.0])
    
    def standardize_point_cloud(self, pcl: NDArray, colors: NDArray, points_per_object: int = None) -> Tuple[NDArray, NDArray]:
        """
        Standardize point cloud by centering and scaling, optionally subsampling.
        
        Args:
            pcl: Nx3 point cloud array
            colors: Nx3 color array
            points_per_object: Maximum number of points to keep (None for no limit)
            
        Returns:
            Tuple of (standardized_points, colors)
        """
        if points_per_object is None:
            points_per_object = self.POINTS_PER_OBJECT
            
        if len(pcl) > points_per_object:
            pt_indices = np.random.choice(pcl.shape[0], points_per_object, replace=False)
            pcl = pcl[pt_indices]
            colors = colors[pt_indices]
            
        center = np.mean(pcl, axis=0)
        scale = np.amax(pcl - np.amin(pcl, axis=0))
        return ((pcl - center) / scale).astype(np.float32) * 0.5, colors
    
    def apply_rotation(self, pcl: NDArray, rotation: NDArray) -> NDArray:
        """Apply rotation to point cloud."""
        # Simple rotation implementation - could be expanded for more complex rotations
        return pcl  # Placeholder implementation
    
    def apply_translation(self, pcl: NDArray, translation: NDArray) -> NDArray:
        """Apply translation to point cloud."""
        return pcl + translation

    # @staticmethod
    # def standardize_point_cloud(pcl, colors, points_per_object=POINTS_PER_OBJECT):
    #     if len(pcl) < points_per_object:
    #         pcl = pcl
    #         colors = colors
    #     else:
    #         pt_indices = np.random.choice(pcl.shape[0], points_per_object, replace=False)
    #         pcl = pcl[pt_indices]
    #         colors = colors[pt_indices]
    #     center = np.mean(pcl, axis=0)
    #     scale = np.amax(pcl - np.amin(pcl, axis=0))
    #     return ((pcl - center) / scale).astype(np.float32) * 0.5, colors

    def generate_xml_content(self, pcl, pcl_colors, big_points = None):
        xml_segments = [self.XML_HEAD]
        for i, point in enumerate(pcl):
            color = pcl_colors[i]
            if big_points is not None:
                if big_points[i]:
                    xml_segments.append(self.XML_BIG_BALL_SEGMENT.format(
                    point[0], point[1], point[2], *color))
                    continue
            xml_segments.append(self.XML_BALL_SEGMENT.format(
                    point[0], point[1], point[2], *color))
        xml_segments.append(self.XML_TAIL)
        return ''.join(xml_segments)

    @staticmethod
    def save_xml_content_to_file(output_file_path, xml_content):
        xml_file_path = f'{output_file_path}.xml'
        with open(xml_file_path, 'w') as f:
            f.write(xml_content)
        return xml_file_path

    @staticmethod
    def render_scene(xml_file_path):
        #mi.set_variant('scalar_rgb') #If you don't have a GPU. It's slower.
        mi.set_variant('cuda_ad_rgb')
        scene = mi.load_file(xml_file_path)
        img = mi.render(scene)
        return img

    @staticmethod
    def save_scene(output_file_path, rendered_scene):
        mi.util.write_bitmap(f'{output_file_path}.png', rendered_scene)

    @staticmethod
    def crop_image(image, crop_box):
        cropped_image = image[crop_box[2]:crop_box[3], crop_box[0]:crop_box[1]]
        return cropped_image

    def render_pcl_and_color(self, pcl, color, output_file_path, big_points = None):
        """Renders a point cloud with optional color info.
        
        Args:
            pcl: Nx3 po
            int cloud.
            color: Nx3 RGB color array, or None in which case x,y,z colormap is generated.
            output_file_path: (Temp) file path to save XML config to.
        
        Returns:
            Image as a HxWx3 numpy array.
        """
        pcl, color = self.standardize_point_cloud(pcl, color)
        pcl = self.apply_rotation(pcl, self.rotation)
        pcl = self.apply_translation(pcl, self.translation)
        xml_content = self.generate_xml_content(pcl, color)
        xml_file_path = self.save_xml_content_to_file(output_file_path, xml_content)
        rendered_scene = self.render_scene(xml_file_path)
        rendered_scene = np.array(mi.Bitmap(rendered_scene).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, True))
        return rendered_scene
    
    # def process(self):
    #     if self.output_path is not None and len(self.output_path) > 0:
    #         save_dir = Path(self.output_path).expanduser().resolve()
    #         save_dir.mkdir(exist_ok=True, parents=True)
    #     else:
    #         save_dir = Path(".").resolve()

    #     pcl_data = self.load_point_cloud()
    #     if len(pcl_data.shape) < 3:
    #         pcl_data = pcl_data[np.newaxis, :, :]

    #     for index, pcl in enumerate(pcl_data):
    #         output_filename = f'{self.filename}_{index:02d}'
    #         output_file_path = save_dir / output_filename
    #         print(f'Processing {output_filename}...')
    #         rendered_scene = self.render_pcl_and_color(pcl, None, output_file_path)
    #         self.save_scene(output_file_path, rendered_scene)
    #         print(f'Finished processing {output_filename}.')



def render_point_cloud_plotly(pcd: NDArray, colors: Optional[NDArray] = None, temp_file: str = 'temp_render') -> go.Figure:
    """
    Render a single point cloud with colors using MitsubaPointCloudRenderer and display in Plotly.
    
    Args:
        pcd: Nx3 point cloud array
        colors: Optional Nx3 RGB color array (values in [0,1]). If None, uses z-coordinate coloring
        temp_file: Temporary file path for rendering (without extension)
    
    Returns:
        Plotly Figure with the rendered point cloud image
    """
    renderer = MitsubaPointCloudRenderer(temp_file, None, None, None)
    rendered_image = renderer.render_pcl_and_color(pcd, colors, temp_file)
    
    fig = px.imshow(rendered_image)
    fig.update_layout(
        title="Rendered Point Cloud",
        xaxis={"visible": False},
        yaxis={"visible": False}
    )
    
    return fig



def concatenate_colored_point_clouds(pcds: Dict[str, NDArray], color_map: Dict[str, NDArray]) -> tuple[NDArray, NDArray]:
    """
    Concatenate multiple point clouds with their associated colors.
    
    Args:
        pcds: Dictionary mapping names to Nx3 point cloud arrays
        color_map: Dictionary mapping names to RGB color arrays (values in [0,1])
                  Each color can be either a single RGB triplet or an array of colors per point
    
    Returns:
        Tuple of (concatenated_points, concatenated_colors) where:
        - concatenated_points: Combined Nx3 point cloud
        - concatenated_colors: Combined Nx3 RGB color array
    """
    all_points = []
    all_colors = []
    
    for name, pcd in pcds.items():
        if name not in color_map:
            raise ValueError(f"Color not specified for point cloud '{name}'")
        
        color = color_map[name]
        
        # Handle single color (broadcast to all points) or per-point colors
        if color.ndim == 1 and len(color) == 3:
            # Single RGB color - broadcast to all points
            point_colors = np.tile(color, (len(pcd), 1))
        elif color.ndim == 2 and color.shape[1] == 3:
            # Per-point colors
            if len(color) != len(pcd):
                raise ValueError(f"Color array length {len(color)} doesn't match point cloud length {len(pcd)} for '{name}'")
            point_colors = color
        else:
            raise ValueError(f"Invalid color shape {color.shape} for point cloud '{name}'. Expected (3,) or (N, 3)")
        
        all_points.append(pcd)
        all_colors.append(point_colors)
    
    concatenated_points = np.concatenate(all_points, axis=0)
    concatenated_colors = np.concatenate(all_colors, axis=0)
    
    return concatenated_points, concatenated_colors

