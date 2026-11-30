import numpy as np 

class SwarmKinematics:
    """
    Manages the global swarm trajectory S(t) and local relative drone states.
    Implements the state composition operator (oplus) and CA kinematic model.
    """
    def __init__(self, p_s0, v_s0, a_s0, R_s0, sigma_a, dt):
        self.p_s = np.array(p_s0, dtype=float)
        self.v_s = np.array(v_s0, dtype=float)
        self.a_s = np.array(a_s0, dtype=float)
        self.R_s = np.array(R_s0, dtype=float)
        self.sigma_a = sigma_a
        self.dt = dt

    def step_global_state(self):
        """
        Properly integrates the global swarm state forward by dt.
        Uses Constant Acceleration kinematics: p = p + v*dt + 0.5*a*dt^2
        """
        self.p_s = self.p_s + self.v_s * self.dt + 0.5 * self.a_s * self.dt**2
        self.v_s = self.v_s + self.a_s * self.dt
        # In a pure CA model, acceleration remains constant. 
        # If you want the swarm to randomly maneuver, you can add process noise to a_s here.

    def get_swarm_state(self):
        return self.p_s, self.v_s, self.a_s, self.R_s


class DroneKinematics:
    """
    Manages the local relative state of a single drone and computes its absolute state.
    """
    def __init__(self, swarm: SwarmKinematics, initial_delta_X):
        self.swarm = swarm
        self.delta_X = np.array(initial_delta_X, dtype=float).reshape(9)
        
        dt = swarm.dt
        I3 = np.eye(3)
        Z3 = np.zeros((3, 3))
        
        self.F_l = np.block([
            [I3, dt*I3, 0.5*dt**2*I3],
            [Z3, I3,    dt*I3],
            [Z3, Z3,    I3]
        ])
        
        self.Gamma_l = np.block([
            [0.5*dt**2*I3],
            [dt*I3],
            [I3]
        ])

    def step_ca_model(self):
        """
        Evolves the local relative state via the CA kinematic model (Eq. 12).
        """
        w_m = np.random.normal(0, self.swarm.sigma_a, size=3)
        self.delta_X = self.F_l @ self.delta_X + self.Gamma_l @ w_m

    def get_absolute_state(self):
        """
        Computes the absolute state X^(n)(t) using the oplus operator (Eq. 9, 10, 11).
        """
        dp = self.delta_X[0:3]
        dv = self.delta_X[3:6]
        da = self.delta_X[6:9]

        p_s, v_s, a_s, R_s = self.swarm.get_swarm_state()

        p_abs = p_s + R_s @ dp
        v_abs = v_s + R_s @ dv
        a_abs = a_s + R_s @ da 

        return np.concatenate([p_abs, v_abs, a_abs])