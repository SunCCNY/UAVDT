import numpy as np 

class DroneVisual:
    def __init__(self, radius_m, intensity):
        self.radius_m = radius_m
        self.intensity = intensity

class Scene:
    def __init__(self, width, height):
        self.W = int(width)
        self.H = int(height)
        self.B_sky = np.zeros((self.H, self.W), dtype=np.float32)
        self.I_f = np.zeros((self.H, self.W), dtype=np.float32)
        self.T_f = np.ones((self.H, self.W), dtype=np.float32)

    def set_background_sky(self, B_sky):
        if B_sky.shape == (self.H, self.W):
            self.B_sky = B_sky.astype(np.float32)
        else:
            raise ValueError("Background sky dimensions must match scene dimensions.")

    def set_foreground_cloud(self, I_f, T_f):
        if I_f.shape == (self.H, self.W) and T_f.shape == (self.H, self.W):
            self.I_f = I_f.astype(np.float32)
            self.T_f = T_f.astype(np.float32)
        else:
            raise ValueError("Foreground cloud dimensions must match scene dimensions.")

    def _draw_disk(self, center_u, center_v, radius_px):
        mask = np.zeros((self.H, self.W), dtype=np.float32)
        r = int(np.ceil(radius_px))
        u_min = int(max(0, center_u - r))
        u_max = int(min(self.W, center_u + r + 1))
        v_min = int(max(0, center_v - r))
        v_max = int(min(self.H, center_v + r + 1))
        
        if u_min >= u_max or v_min >= v_max:
            return mask
            
        yy, xx = np.ogrid[v_min:v_max, u_min:u_max]
        dist_sq = (xx - center_u)**2 + (yy - center_v)**2
        local_mask = (dist_sq <= radius_px**2).astype(np.float32)
        mask[v_min:v_max, u_min:u_max] = local_mask
        return mask

    def render(self, camera, drones_kin, drones_vis, false_alarms=None):
        G_c = self.B_sky.copy()
        drone_data = []
        
        # Process real drones
        for kin, vis in zip(drones_kin, drones_vis):
            X_abs = kin.get_absolute_state()
            p_abs = X_abs[0:3]
            q = camera.project(p_abs)
            u, v = q[0], q[1]
            
            p_rel = p_abs - camera.C_c
            p_cam = camera.R_c @ p_rel
            Z_c = p_cam[2]
            
            if Z_c <= 0:
                continue
                
            f_avg = (camera.f_x + camera.f_y) / 2.0
            r_px = (vis.radius_m * f_avg) / Z_c
            drone_data.append({'u': u, 'v': v, 'Z_c': Z_c, 'r_px': r_px, 'intensity': vis.intensity})

        # Process false alarms (static objects)
        if false_alarms is not None:
            for p_abs, vis in false_alarms:
                q = camera.project(p_abs)
                u, v = q[0], q[1]
                
                p_rel = p_abs - camera.C_c
                p_cam = camera.R_c @ p_rel
                Z_c = p_cam[2]
                
                if Z_c <= 0:
                    continue
                    
                f_avg = (camera.f_x + camera.f_y) / 2.0
                r_px = (vis.radius_m * f_avg) / Z_c
                drone_data.append({'u': u, 'v': v, 'Z_c': Z_c, 'r_px': r_px, 'intensity': vis.intensity})

        # Sort all objects by depth (farthest first)
        drone_data.sort(key=lambda x: x['Z_c'], reverse=True)

        # Z-buffering
        for d in drone_data:
            M_n = self._draw_disk(d['u'], d['v'], d['r_px'])
            G_c[M_n > 0] = d['intensity']

        G_c = self.I_f + self.T_f * G_c
        return G_c