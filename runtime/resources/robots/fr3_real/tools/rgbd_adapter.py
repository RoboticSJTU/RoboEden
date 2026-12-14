"""Convert SDK native RGB/XYZ into the undistorted RGB-D contract of RoboEden.

No device acquisition, robot commands, depth bias correction, or hole filling.
Requires numpy and opencv-python. Pixels use integer-center OpenCV coordinates.
"""
import json
from pathlib import Path
import cv2
import numpy as np

class RGBDAdapter:
    def __init__(self, robot_directory=None):
        self.directory=Path(robot_directory) if robot_directory else Path(__file__).resolve().parents[1]
        self.raw=json.loads((self.directory/'raw_camera_parameters.json').read_text())['cameras']
        self.maps={}
        for role,c in self.raw.items():
            col=c['color'];K=np.array(col['K'],float);D=np.array(col['D'],float);shape=(col['width'],col['height'])
            mx,my=cv2.initUndistortRectifyMap(K,D,None,K,shape,cv2.CV_32FC1)
            valid=(mx>=0)&(my>=0)&(mx<shape[0]-1)&(my<shape[1]-1)
            self.maps[role]=(mx,my,valid)

    def convert(self,role,serial_number,rgb,xyz_depth_m,raw_depth):
        """Return aligned rectified RGB uint8 and optical-Z depth float32 in m.

        xyz_depth_m must come from the SDK PointsFrame:
        xyz_buffer * points_frame.get_position_value_scale() / 1000.
        raw_depth is the SAME native uint16 frame, used to reject 0/65535.
        RGB must be RGB channel order, not BGR. Match frame timestamps upstream.
        """
        c=self.raw[role]
        if serial_number!=c['serial_number']:raise ValueError('Camera serial mismatch')
        col=c['color'];w,h=col['width'],col['height'];di=c['native_depth']['intrinsics']
        rgb=np.asarray(rgb);xyz=np.asarray(xyz_depth_m);raw=np.asarray(raw_depth)
        if rgb.shape!=(h,w,3) or rgb.dtype!=np.uint8:raise ValueError('Wrong RGB stream shape/type; re-read active intrinsics if profile changed')
        if xyz.shape!=(di['height'],di['width'],3) or raw.shape!=xyz.shape[:2] or raw.dtype!=np.uint16:raise ValueError('Wrong native depth/XYZ shape/type')
        good=np.isfinite(xyz).all(2)&(xyz[:,:,2]>0)&(raw!=0)&(raw!=65535)
        native=xyz[good];T=np.array(c['T_color_optical_depth_optical']);points=native@T[:3,:3].T+T[:3,3]
        points=points[np.isfinite(points).all(1)&(points[:,2]>0)];K=np.array(col['K'],float)
        projected=points@K.T;uv=projected[:,:2]/projected[:,2,None]
        in_image=(uv[:,0]>=-.5)&(uv[:,0]<w-.5)&(uv[:,1]>=-.5)&(uv[:,1]<h-.5)
        pixels=np.floor(uv[in_image]+.5).astype(np.int64);z=points[in_image,2]
        flat=np.full(w*h,np.inf,np.float32);np.minimum.at(flat,pixels[:,1]*w+pixels[:,0],z)
        depth=flat.reshape(h,w);depth[~np.isfinite(depth)]=0
        mx,my,valid=self.maps[role];rectified=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);depth[~valid]=0
        return {'rgb':rectified,'depth_m':depth,'K':K,'pixel_center_offset':0.0,'camera_name':role,'serial_number':serial_number,
                'depth_correction_applied':False,'unknown_depth_is_zero':True}
