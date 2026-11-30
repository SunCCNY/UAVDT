import numpy as np 
from scipy.special import j1
from scipy.signal import fftconvolve

class Optics:
    """
    Computes the Point Spread Function (PSF) and applies spatio-temporal optical blur.
    Implements Eq. 16, 17, 18, and 19.
    """
    def __init__(self, aperture_diameter, focal_length, wavelength, pixel_pitch, kernel_size=31):
        """
        :param aperture_diameter: D_c (m)
        :param focal_length: F_c (m)
        :param wavelength: lambda (m), typically ~500e-9 for visible light
        :param pixel_pitch: rho (m/pixel)
        :param kernel_size: Size of the discrete PSF kernel (must be odd)
        """
        self.D_c = aperture_diameter
        self.F_c = focal_length
        self.lam = wavelength
        self.rho = pixel_pitch
        self.kernel_size = kernel_size if kernel_size % 2 != 0 else kernel_size + 1
        
        # Pre-calculate the static Airy disk PSF (Eq. 16)
        self.P_a = self._generate_airy_psf()

    def _generate_airy_psf(self):
        """
        Generates the static Airy disk PSF kernel (Eq. 16).
        """
        K = self.kernel_size
        center = K // 2
        
        # Create a meshgrid of pixel coordinates
        yy, xx = np.meshgrid(np.arange(K), np.arange(K), indexing='ij')
        
        # Convert pixel offsets to physical distances on the sensor (meters)
        u_m = (xx - center) * self.rho
        v_m = (yy - center) * self.rho
        
        # Radial distance r = sqrt(u^2 + v^2)
        r = np.sqrt(u_m**2 + v_m**2)
        
        # Calculate the argument for the Bessel function: x = (pi * D_c * r) / (lambda * F_c)
        x = (np.pi * self.D_c * r) / (self.lam * self.F_c)
        
        # Avoid division by zero at the center
        # The limit of 2*J1(x)/x as x->0 is 1
        P_a = np.ones_like(x)
        mask = x > 1e-10
        P_a[mask] = (2 * j1(x[mask]) / x[mask])**2
        
        # Normalize so that the sum of the kernel is 1 (N_a normalization)
        P_a /= np.sum(P_a)
        return P_a

    def _generate_turbulence_psf(self, sigma_t_pixels):
        """
        Generates the dynamic atmospheric turbulence PSF kernel (Eq. 17).
        :param sigma_t_pixels: Standard deviation of the blur in pixels
        """
        K = self.kernel_size
        center = K // 2
        yy, xx = np.meshgrid(np.arange(K), np.arange(K), indexing='ij')
        
        # Gaussian formula
        P_t = np.exp(-((xx - center)**2 + (yy - center)**2) / (2 * sigma_t_pixels**2))
        
        # Normalize so that the sum is 1
        P_t /= np.sum(P_t)
        return P_t

    def get_combined_psf(self, sigma_t_pixels=0.0):
        """
        Computes the combined time-varying PSF by convolving Airy and Turbulence (Eq. 18).
        """
        if sigma_t_pixels <= 0:
            return self.P_a
        
        P_t = self._generate_turbulence_psf(sigma_t_pixels)
        # Convolve Airy with Turbulence
        P_c = fftconvolve(self.P_a, P_t, mode='same')
        P_c /= np.sum(P_c) # Re-normalize
        return P_c

    def apply_blur(self, G_c, sigma_t_pixels=0.0):
        """
        Applies the optical blur to the composite scene (Eq. 19).
        S_c(u, v; t) = [G_c * P_c](u, v)
        """
        P_c = self.get_combined_psf(sigma_t_pixels)
        
        # Use FFT convolution for speed on large images
        S_c = fftconvolve(G_c, P_c, mode='same')
        return S_c