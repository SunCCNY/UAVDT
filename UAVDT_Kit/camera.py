import numpy as np 

class Camera:
    """
    Represents a physical camera with intrinsics, extrinsics, and timing parameters.
    """
    def __init__(self, F_c, rho_x, rho_y, W_c, H_c, C_c, R_c, delta_b, delta_c, delta_offset):
        """
        Initialize camera parameters.
        :param F_c: Physical focal length (m)
        :param rho_x: Pixel pitch in x (m/pixel)
        :param rho_y: Pixel pitch in y (m/pixel)
        :param W_c: Sensor width (pixels)
        :param H_c: Sensor height (pixels)
        :param C_c: 3D center of aperture plane in WCS (3,)
        :param R_c: Rotation matrix from WCS to camera coords (3, 3)
        :param delta_b: Base framerate period (s)
        :param delta_c: Exposure time (s)
        :param delta_offset: Temporal offset delta_c (s)
        """
        self.F_c = F_c
        self.rho_x = rho_x
        self.rho_y = rho_y
        self.W_c = int(W_c)
        self.H_c = int(H_c)
        
        # Intrinsic parameters (Eq. 2, 3)
        self.f_x = F_c / rho_x
        self.f_y = F_c / rho_y
        self.c_x = W_c / 2.0
        self.c_y = H_c / 2.0
        self.K_c = np.array([
            [self.f_x, 0,       self.c_x],
            [0,        self.f_y, self.c_y],
            [0,        0,        1]
        ])
        
        # Extrinsic parameters (Eq. 1)
        self.C_c = np.array(C_c, dtype=float).reshape(3)
        self.R_c = np.array(R_c, dtype=float)
        self.t_c = -self.R_c @ self.C_c
        
        # Timing parameters (Eq. 13)
        self.delta_b = delta_b
        self.delta_c = delta_c
        self.delta_offset = delta_offset

    def compute_fov(self):
        """Calculates horizontal and vertical Field of View in radians (Eq. 4)."""
        fov_x = 2 * np.arctan(self.W_c / (2 * self.f_x))
        fov_y = 2 * np.arctan(self.H_c / (2 * self.f_y))
        return fov_x, fov_y

    def get_exposure_window(self, k):
        """
        Returns the exposure time window [t_start, t_end] for frame k (Eq. 13).
        """
        t_kc = k * self.delta_b + self.delta_offset
        return t_kc, t_kc + self.delta_c

    def update_pose(self, C_c_t, R_c_t):
        """Updates camera pose for moving platforms (time-varying C_c(t), R_c(t))."""
        self.C_c = np.array(C_c_t, dtype=float).reshape(3)
        self.R_c = np.array(R_c_t, dtype=float)
        self.t_c = -self.R_c @ self.C_c

    def project(self, p):
        """
        Projects a 3D point or array of 3D points in WCS to 2D pixel coordinates (Eq. 5, 6).
        :param p: 3D point(s) in WCS, shape (3,) or (N, 3)
        :return: 2D pixel coordinates (u, v), shape (2,) or (N, 2)
        """
        p = np.array(p, dtype=float)
        input_ndim = p.ndim
        if input_ndim == 1:
            p = p.reshape(1, -1) # Convert single point to (1, 3)

        # Calculate relative displacement (p - C_c)
        p_rel = p - self.C_c
        
        # Rotate into camera frame (R_c * (p - C_c))
        p_cam = (self.R_c @ p_rel.T).T # Shape (N, 3)
        
        # Scale onto pixel grid (K_c * p_cam)
        p_pix_hom = (self.K_c @ p_cam.T).T # Shape (N, 3)
        
        # Dehomogenize (divide by depth w)
        w = p_pix_hom[:, 2:3]
        w[w == 0] = 1e-9 # Avoid division by zero
        q = p_pix_hom[:, :2] / w
        
        if input_ndim == 1:
            return q[0] # Return shape (2,)
        return q # Return shape (N, 2)