import numpy as np 

class Sensor:
    def __init__(self, mu_dark, sigma_read):
        self.mu_dark = mu_dark
        self.sigma_read = sigma_read

    def render_frame(self, camera, swarm, drones_kin, drones_vis, scene, optics, sigma_turbulence=0.0, false_alarms=None):
        G_c = scene.render(camera, drones_kin, drones_vis, false_alarms=false_alarms)
        S_c = optics.apply_blur(G_c, sigma_t_pixels=sigma_turbulence)
        return S_c

    def apply_noise(self, Lambda, camera):
        pixel_area = camera.rho_x * camera.rho_y
        Lambda_total = Lambda * pixel_area + self.mu_dark
        Lambda_total[Lambda_total < 0] = 0
        N = np.random.poisson(Lambda_total)
        Y = N + np.random.normal(loc=0.0, scale=self.sigma_read, size=N.shape)
        Y[Y < 0] = 0
        return Y