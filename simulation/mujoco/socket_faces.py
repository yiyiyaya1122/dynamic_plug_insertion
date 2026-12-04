"""Non-contact three-slot face on the socket carriage, for vision follow experiments."""
import numpy as np


def add_socket_face(socket, feature, mujoco, *, name="vision_cn3"):
    if feature["socket_type"] != "cn3":
        raise ValueError(f"No simulated face for {feature['socket_type']}")
    origin = np.asarray(feature["face_offset_m"],float)
    # Aperture centres average to the reference point. Rasterized strips leave
    # actual openings with a recessed dark back; no segmentation IDs are read.
    slots = [(0.,0.012,0.), (-0.012,-0.006,30.), (0.012,-0.006,-30.)]
    step = 0.0005
    coords = np.arange(-49,50)*step
    yy,zz = np.meshgrid(coords,coords)
    solid = np.ones(yy.shape,bool)
    for y,z,angle in slots:
        a = np.radians(angle)
        u,v = yy-y,zz-z
        solid &= ~((abs(u*np.cos(a)-v*np.sin(a))<0.0019) &
                   (abs(u*np.sin(a)+v*np.cos(a))<0.005))
    def box(suffix, offset, size, gray):
        socket.add_geom(name=f"{name}_{suffix}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(origin+offset).tolist(),
                        size=size, rgba=[gray,gray,gray,1], contype=0, conaffinity=0, mass=0)
    half = (coords.size*step)/2
    box("cavity", [0.006,0,0],[0.001,half,half],0.025)
    # Merge identical consecutive scanlines to keep the scene small.
    start=0
    for end in range(1,len(coords)+1):
        if end<len(coords) and np.array_equal(solid[end],solid[start]):
            continue
        edges=np.flatnonzero(np.diff(np.r_[False,solid[start],False]))
        for left,right in edges.reshape(-1,2):
            box(f"face_{start}_{left}", [0.0005,(coords[left]+coords[right-1])/2,(coords[start]+coords[end-1])/2],
                [0.0005,(right-left)*step/2,(end-start)*step/2],0.87)
        start=end
