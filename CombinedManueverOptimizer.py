### Imports
import numpy as np
from scipy.optimize import differential_evolution
from scipy.optimize import direct, minimize
import time
### Dependencies
try:
    import pykep as pk
except ImportError:
    raise ImportError("PyKEP is required for orbital element conversions. Install with: pip install pykep")
import matplotlib.pyplot as plt
# Combined Manuever Optimizer Class
class CombinedManueverOptimizer:
    def __init__(self, depot_params: dict, target_params: dict,
                 constraints: dict, constants: dict, fast_mode: bool = False):
        ### Set constants
        self.mu = constants["mu"] #km^3/s^2
        
        ### Set inputs
        self.depot_params = depot_params
        self.target_params = target_params
               
        ### Fast mode for use in outer optimization loops
        self.fast_mode = fast_mode
        
        #### Set constraints
        #   delta v maximum
        try:
            self.delta_v_max = constraints["delta_v_max"] #km/s
        except:
            #default 100 km/s
            self.delta_v_max = 0.9 #km/s
        #   perigee minimum
        try:
            self.perigee_min = constraints["perigee_min"] #km
        except:
            #default 100 km
            self.perigee_min = 100 #km
    
    def calcPropagatedState(self, orbit_params, t, return_full_trajectory=False):
        """
        Propagate orbital state to time t.

        Args:
            orbit_params: Dictionary of orbital elements
            t: Time to propagate to (seconds)
            return_full_trajectory: If True, returns full trajectory. If False (default),
                                   only returns final state (much faster).

        Returns:
            If return_full_trajectory=False: (r, v) - final position and velocity
            If return_full_trajectory=True: (rs, vs, times) - full trajectory arrays
        """
        r0, v0 = orbital_elements_to_state(orbit_params, self.mu)

        if return_full_trajectory:
            # Use full propagation for plotting/visualization
            rs, vs, times = propagate_trajectory(r0, v0, t, self.mu)
            return rs, vs, times
        else:
            # PERFORMANCE: Direct single-point propagation (much faster)
            r, v = pk.propagate_lagrangian(r0, v0, t, self.mu)
            return np.array(r), np.array(v)
    
    # objective function
    def objective_function(self, x):
        t_phase, tof = x
        
        # un-modded function value
        t_response = t_phase + tof
        #print(f"t_response = {t_response}")
        
        # Calc depot state at t = t_phase
        depot_r, depot_v = self.calcPropagatedState(self.depot_params, t_phase, return_full_trajectory=False)
        # Calc target state at t = t_phase + tof
        target_r, target_v = self.calcPropagatedState(self.target_params, t_response, return_full_trajectory=False)
        
        # Calc delta_v
        delta_v, v_dep = self.LambertDeltaV(depot_r, depot_v, target_r, target_v, tof)
        
        # Calc perigee
        perigee = self.calculate_perigee(depot_r, v_dep)
        
        ### Penaltys
        ## Inequality constraints
        mu_g = 4.0
        # delta_v penalty
        g_deltav = max(0, delta_v - self.delta_v_max)*1e5
        #print(f"delta v = {delta_v}")
        # perigee penalty
        g_perigee = max(0, self.perigee_min - perigee)*1e6
        #print(f"perigee = {perigee}")
        #negative time penalties to use Nelder-Mead method
        g_phase_time =max(0, -t_phase)*1e1
        g_flight_time =max(0, -tof)*1e1
        
        # total inequality penalty
        ineq_penalty = mu_g/2*(g_deltav**2 + g_perigee**2 + g_phase_time**2 + g_flight_time**2)
        
        #final objective value
        f = t_response + ineq_penalty
        #print(f"f = {f}")
        #time.sleep(5)
        
        return f
    
    # Lambert soltuion function that finds the lowest delta-v solution with Lambert's equation, testing multiple number of revolutions
    def LambertDeltaV(self, depot_r, depot_v, target_r, target_v, tof):
        min_total_dv = 1e10
        best_v_dep = np.array([0,0,0])
        
        '''# Convert to astropy units for poliastro
        k = self.mu * (u.km**3 / u.s**2)
        r1 = depot_r * u.km
        r2 = target_r * u.km
        tof_u = tof * u.s

        # Iterate through revolution counts (0, 1, 2...)
        for revs in range(0, 2): 
            #print(f"TESTING {revs} revolutions!")
            try:
                # Handle list return from poliastro
                # izzo.lambert returns a list of (v1, v2) tuples (short/long way)
                solutions = izzo.lambert(k, r1, r2, tof_u, M=revs)
                
                for (v_dep_u, v_arr_u) in solutions:
                    v_dep = v_dep_u.value
                    v_arr = v_arr_u.value
                    #print(v_dep_u)
                    #print(v_arr_u)
                    
                    
                    # Calculate SCALAR Delta V sum
                    dv1 = np.linalg.norm(v_dep - depot_v)
                    dv2 = np.linalg.norm(target_v - v_arr)
                    total_dv = dv1 + dv2
                    #print(total_dv)
                    #time.sleep(.1)
                    if total_dv < min_total_dv:
                        min_total_dv = total_dv
                        best_v_dep = v_dep
                        #print("UPDATED")
                        #time.sleep(1)
                        
            except Exception:
                # Solver might fail for certain geometries/revs
                pass
                
        return min_total_dv, best_v_dep'''
        r1 = tuple(depot_r)
        r2 = tuple(target_r)
        # Iterate through revolutions (0 to 1 like your original code)
        # PyKEP allows specifying cw (clockwise) or not. 
        # Usually we check both or rely on the geometry. 
        # For general cases, PyKEP's lambert_problem returns all solutions.
        try:
            # pk.lambert_problem(r1, r2, tof, mu, cw, N)
            # We try N=0 (direct) and N=1 (1 rev). 
            # Note: You might need to check both cw=False and cw=True if geometry is unknown,
            # but typically for transfers standard prograde is dominant.
            for revs in range(0, 10):
                # Check both "short" and "long" way (cw argument in pykep often handles this)
                # PyKEP Lambert returns a list of LambertProblem objects or solutions
                l = pk.lambert_problem(r1, r2, tof, self.mu, False, revs)
                
                # Iterate through all solutions found by PyKEP
                for i in range(l.get_Nmax() + 1): 
                    v_dep_vec = np.array(l.get_v1()[i])
                    v_arr_vec = np.array(l.get_v2()[i])
                    
                    dv1 = np.linalg.norm(v_dep_vec - depot_v)
                    dv2 = np.linalg.norm(target_v - v_arr_vec)
                    total_dv = dv1 + dv2
                    
                    if total_dv < min_total_dv:
                        min_total_dv = total_dv
                        best_v_dep = v_dep_vec
            
    
        except Exception:
            pass
                
        return min_total_dv, best_v_dep
        
    # Calculate perigee
    def calculate_perigee(self, r, v):
        r_mag = np.linalg.norm(r)
        v_mag = np.linalg.norm(v)
        if r_mag == 0: return 0
        e_vec = (1.0 / self.mu) * ((v_mag**2 - self.mu / r_mag) * r - np.dot(r, v) * v)
        e = np.linalg.norm(e_vec)
        h = np.linalg.norm(np.cross(r, v))
        p = h**2 / self.mu
        if 1 + e == 0: return 0
        return p / (1 + e)
    
    # Optimize fucntion
    def optimize(self, phase_bounds=(0, 24*3600*3), transfer_bounds=(100, 80000)):
        #print(f"Optimizing: Phasing [{phase_bounds[0]}, {phase_bounds[1]}] s, Transfer [{transfer_bounds[0]}, {transfer_bounds[1]}] s")
        opt_mode = "NELDERMEAD"
        opt_mode = "DIRECT"
        '''
        result = differential_evolution(
            self.objective_function, 
            bounds=[phase_bounds, transfer_bounds],
            strategy='best1bin',
            maxiter=1000,
            popsize=40,
            tol=1e-4,
            disp=False
        )
        '''
        if opt_mode == "GA":
            result = differential_evolution(
                self.objective_function, 
                bounds=[phase_bounds, transfer_bounds],
                strategy='best1bin',
                maxiter=1000,
                popsize=40,
                tol=1e-4,
                disp=False
            )
        elif opt_mode == "DIRECT":
        
            result = direct(
                self.objective_function,
                bounds=[phase_bounds, transfer_bounds],
                maxiter=1000
            ) 
        elif opt_mode == "NELDERMEAD":
        
            best_result = None
            best_score = 9999999999999
            
            # PERFORMANCE: Reduce iterations in fast mode
            if self.fast_mode:
                n_starts = 16  # Only 2 starting points instead of 4
                max_iter = 200  # Only 50 iterations instead of 200
            else:
                n_starts = 16  # Full 4 starting points
                max_iter = 200  # Full 200 iterations
            
            starts = []
            
            for i in [.1, .25, .5]:
                for j in [.1, .25, .5]:
                    t1 = i*(phase_bounds[1] - phase_bounds[0])+phase_bounds[0]
                    t2 = j*(transfer_bounds[1] - transfer_bounds[0])+transfer_bounds[0]
                    starts.append([t1,t2])
            
            for i in range(n_starts):
                    # 2. Generate random x0 uniformly within bounds
                # x0 = low + rand * (high - low)
                #t1 = np.random.uniform(phase_bounds[0], phase_bounds[1])
                #t2 = np.random.uniform(transfer_bounds[0], transfer_bounds[1])
               # print(t1)
                #print(t2)
                x0 = starts[i]
                
                #print(f"\n--- Run {i+1}/{n_starts} (Start: {np.round(x0, 2)}) ---")
                
                # 3. Run Optimization
                # Note: We must restrict Nelder-Mead to respect bounds manually if it tries to go outside.
                # Standard Nelder-Mead doesn't strictly enforce bounds, but starting inside helps.
                try:
                    res = minimize(
                        self.objective_function,
                        x0=x0,
                        method='Nelder-Mead',
                        options={'disp': False, 'maxiter': max_iter, 'xatol': 1e-4}
                    )
                    
                    # 4. Compare and store best result
                    if res.fun < best_score:
                        #print(f"  >>> New Best Found: {res.fun:.4f}")
                        best_score = res.fun
                        best_result = res
                    #else:
                        #print(f"  (Score {res.fun:.4f} did not beat {best_score:.4f})")
                        
                except Exception as e:
                    import traceback
                    print(f"  Run {i+1} failed: {e}")
                    traceback.print_exc()              
            # If all runs failed, fall back to DIRECT method
            if best_result is None:
                print("  Warning: All Nelder-Mead runs failed, falling back to DIRECT method")
                result = direct(
                    self.objective_function,
                    bounds=[phase_bounds, transfer_bounds],
                    maxiter=1000
                )
            else:
                result = best_result
        else:
            #backup is direct
            result = direct(
                self.objective_function,
                bounds=[phase_bounds, transfer_bounds],
                maxiter=1000
            ) 
        
        
        t_phase, tof = result.x
        
        # Recompute final details for output
        depot_r, depot_v = self.calcPropagatedState(self.depot_params, t_phase, return_full_trajectory=False)
        target_r, target_v = self.calcPropagatedState(self.target_params, t_phase+tof, return_full_trajectory=False)
        delta_v_L, _ = self.LambertDeltaV(depot_r, depot_v, target_r, target_v, tof)
                
        return t_phase, tof, delta_v_L
    def get_transfer_trajectory(self, t_phase, tof, n_points=100):
        """
        Get the full transfer trajectory for visualization.

        Args:
            t_phase: Phasing time (seconds)
            tof: Transfer time of flight (seconds)
            n_points: Number of points for trajectory

        Returns:
            Dictionary with trajectory data for plotting:
                - depot_trajectory: (positions, velocities, times) during phasing
                - transfer_trajectory: Lambert arc positions
                - target_trajectory: (positions, velocities, times)
        """
        # Get depot trajectory during phasing
        depot_traj = self.calcPropagatedState(self.depot_params, t_phase, return_full_trajectory=True)

        # Get target trajectory
        target_traj = self.calcPropagatedState(self.target_params, t_phase + tof, return_full_trajectory=True)

        # Get states at transfer points
        depot_r, depot_v = depot_traj[0][-1], depot_traj[1][-1]  # Final state
        target_r, target_v = target_traj[0][-1], target_traj[1][-1]

        # Compute Lambert arc
        delta_v, v_dep = self.LambertDeltaV(depot_r, depot_v, target_r, target_v, tof)
        transfer_positions, transfer_velocities, transfer_times = propagate_trajectory(
            depot_r, v_dep, tof, self.mu, n_points=n_points
        )

        return {
            'depot_phase': depot_traj,
            'transfer_arc': (transfer_positions, transfer_velocities, transfer_times),
            'target': target_traj,
            'delta_v': delta_v
        }
### General Helper fucntions
# Orbit Propagation
def propagate_trajectory(
    r0: np.ndarray,
    v0: np.ndarray,
    tof: float,
    mu: float,
    n_points: int = 2
):
    """
    Propagate Keplerian orbit from initial state.

    Args:
        r0: Initial position (km)
        v0: Initial velocity (km/s)
        tof: Time of flight (seconds)
        n_points: Number of trajectory points
        mu: Gravitational parameter (km^3/s^2)

    Returns:
        (positions, velocities, times) as numpy arrays
    """
    times = np.linspace(0, tof, n_points)
    positions = np.zeros((n_points, 3))
    velocities = np.zeros((n_points, 3))

    for i, t in enumerate(times):
        # Propagate using PyKEP
        r, v = pk.propagate_lagrangian(r0, v0, t, mu)
        positions[i] = r
        velocities[i] = v

    return positions, velocities, times

# Orbital elements to pos/vel
def orbital_elements_to_state(
    orbital_params,
    mu
):
    """
    Convert orbital elements to Cartesian state vectors.

    Args:
        orbital_params: Dictionary with keys:
            - altitude: semi-major axis altitude (km)
            - eccentricity: orbital eccentricity
            - inclination: inclination (degrees)
            - raan: right ascension of ascending node (degrees)
            - argument_of_periapsis: argument of periapsis (degrees)
            - true_anomaly: true anomaly (degrees)
        mu: Gravitational parameter (km^3/s^2)

    Returns:
        (position, velocity) as numpy arrays in km and km/s
    """

    # Extract parameters and convert to radians
    a = 6378.137 + orbital_params['altitude']  # Semi-major axis from center
    e = orbital_params['eccentricity']
    i = np.radians(orbital_params['inclination'])
    raan = np.radians(orbital_params['raan'])
    omega = np.radians(orbital_params['argument_of_periapsis'])
    nu = np.radians(orbital_params['true_anomaly'])

    # Use PyKEP's par2ic (orbital parameters to initial conditions)
    # par2ic expects: (a, e, i, Omega, omega, nu, mu)
    r, v = pk.par2ic([a, e, i, raan, omega, nu], mu)

    return np.array(r), np.array(v)

def generate_porkchop_plot(optimizer, phase_bounds, transfer_bounds, resolution=30):
    """
    Generates a Delta-V contour plot (Porkchop plot) for the specific maneuver.
    
    Args:
        optimizer: Instance of CombinedManueverOptimizer
        phase_bounds: Tuple (min, max) for phasing wait time (seconds)
        transfer_bounds: Tuple (min, max) for time of flight (seconds)
        resolution: Grid size (resolution x resolution). Warning: High values 
                    will differ significantly in runtime due to Lambert iterations.
    """
    print(f"Generating Porkchop Plot ({resolution}x{resolution} grid)...")
    
    # Create grid
    t_phase_vals = np.linspace(phase_bounds[0], phase_bounds[1], resolution)
    t_transfer_vals = np.linspace(transfer_bounds[0], transfer_bounds[1], resolution)
    
    X, Y = np.meshgrid(t_phase_vals, t_transfer_vals)
    Z = np.zeros_like(X)
    
    # Iterate through grid
    # Note: Z[row, col] corresponds to Y[row, col] (transfer) and X[row, col] (phase)
    for i in range(resolution):
        for j in range(resolution):
            t_ph = X[i, j]
            tof = Y[i, j]
            
            # 1. Propagate Depot to t_ph
            depot_r, depot_v = optimizer.calcPropagatedState(optimizer.depot_params, t_ph, return_full_trajectory=False)
            
            # 2. Propagate Target to t_ph + tof
            target_r, target_v = optimizer.calcPropagatedState(optimizer.target_params, t_ph + tof, return_full_trajectory=False)
            
            # 3. Solve Lambert
            # We use the optimizer's method to ensure consistency
            dv, _ = optimizer.LambertDeltaV(depot_r, depot_v, target_r, target_v, tof)
            
            # Cap extremely high DV for better color contrast in the plot
            if dv > 10.0: 
                dv = 10.0
            
            Z[i, j] = dv

    # Plotting
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Contour plot
    # levels=30 gives good granularity
    cp = ax.contourf(X, Y, Z, levels=30, cmap='turbo')
    cbar = fig.colorbar(cp)
    cbar.set_label('Delta-V (km/s)', rotation=270, labelpad=20)
    
    # Formatting
    ax.set_title(f"Porkchop Plot: Phase Time vs. Transfer Time")
    ax.set_xlabel("Phasing Wait Time (s)")
    ax.set_ylabel("Transfer Time of Flight (s)")
    
    # Optional: Highlight the constraint limit
    # Draws a white line at your max delta_v
    ax.contour(X, Y, Z, levels=[optimizer.delta_v_max], colors='white', linestyles='dashed', linewidths=2)
    
    plt.grid(True, alpha=0.3)
    plt.show()

#Test cases
if __name__ == "__main__":
    # Constants
    mu_earth = 398600.4418
    
    print("---------------------------------------------------")
    print("TEST CASE 1: Hohmann Transfer Comparison")
    print("---------------------------------------------------")
    # Setup: Two circular orbits, coplanar.
    # Inner: 500 km alt. Outer: 1500 km alt.
    # We set true anomaly such that they are 180 degrees apart at transfer midpoint.
    # Actually, simpler: Just let the optimizer find the phasing.
    
    depot_params = {
        'altitude': 20000.0, 'eccentricity': 0.0, 'inclination': 0.0,
        'raan': 0.0, 'argument_of_periapsis': 10.0, 'true_anomaly': 180.0
    }
    
    target_params = {
        'altitude': 35786.0, 'eccentricity': 0.0, 'inclination': 0.0,
        'raan': 0.0, 'argument_of_periapsis': 0.0, 'true_anomaly': 180.0
    }
    
    # Calculate theoretical Hohmann values
    r1 = 6378.137 + 25000
    r2 = 6378.137 + 35786
    v1 = np.sqrt(mu_earth/r1)
    v2 = np.sqrt(mu_earth/r2)
    at = (r1+r2)/2
    v_perigee_trans = np.sqrt(mu_earth * (2/r1 - 1/at))
    v_apogee_trans = np.sqrt(mu_earth * (2/r2 - 1/at))
    
    dv_theo = abs(v_perigee_trans - v1) + abs(v2 - v_apogee_trans)
    tof_theo = np.pi * np.sqrt(at**3 / mu_earth)

    print(f"Theoretical Hohmann DV: {dv_theo:.4f} km/s")
    print(f"Theoretical Hohmann TOF: {tof_theo:.1f} s")

    # Set limits slightly looser than Hohmann to see if optimizer finds something close or better
    dv_limit = 2.0 # Allow 0.9 km/s
    constraints = {"delta_v_max": dv_limit, "perigee_min": 100.0}
    constants = {"mu": mu_earth}
    
    opt = CombinedManueverOptimizer(depot_params, target_params, constraints, constants)
    
    # Run optimization minimizing time
    # We expect it to find a transfer faster than Hohmann but within the DV budget
    t_phase, t_transfer, dv = opt.optimize()
    
    print(f"Lambert Result -> Phase: {t_phase:.1f}s, Transfer: {t_transfer:.1f}s, Total: {(t_phase+t_transfer):.1f}s, DV: {dv:.4f} km/s")
    
    if dv <= dv_limit and (t_phase + t_transfer) <= (tof_theo * 1.2): # Allow some slack for phasing
         print("[PASSED] Lambert solution found within DV limit and reasonable time.")
         if (t_phase + t_transfer) < tof_theo and dv > dv_theo:
             print("         Note: Found a faster transfer than Hohmann (higher DV).")
    else:
         print(f"[FAILED] Solution not within limits. DV: {dv:.4f} vs {dv_limit:.4f}")

    '''
    print("\n---------------------------------------------------")
    print("TEST CASE 2: Phasing (Rendezvous) Logic")
    print("---------------------------------------------------")
    # Setup: Target is in SAME orbit as Depot, but 10 degrees ahead.
    # Direct transfer is very expensive. Phasing is required.
    
    target_params_phase = depot_params.copy()
    target_params_phase['altitude'] = 510.0 # Slightly higher to force transfer logic
    target_params_phase['true_anomaly'] = 10.0 # Ahead
    
    # Tight DV constraint to force phasing
    constraints_phase = {"delta_v_max": 0.5, "perigee_min": 200.0}
    
    opt_phase = CombinedManueverOptimizer(depot_params, target_params_phase, constraints_phase, constants)
    
    # Allow long phasing time to let them align
    t_phase, t_transfer, dv = opt_phase.optimize()
    
    print(f"Phasing Result -> Phase: {t_phase:.1f}s, Transfer: {t_transfer:.1f}s, DV: {dv:.4f} km/s")
    
    if t_phase > 100 and dv < constraints_phase['delta_v_max']:
        print("[PASSED] Optimizer utilized phasing time to reduce DV cost below limit.")
    else:
        print(f"[FAILED] Optimizer failed to phase correctly. Phase time: {t_phase:.1f}s, DV: {dv:.4f}")
    '''
    generate_porkchop_plot(opt, phase_bounds=(0, 100000), transfer_bounds=(0, 100000), resolution=500)
    
    # variance and time test
    results_list = []
    start = time.time()
    for i in range (0,100):
        print(f"i = {i}")
        t_phase, t_transfer, dv = opt.optimize()
        t_total = t_phase + t_transfer
        results_list.append(t_total)
    end = time.time()
    runtime = end-start
    results_array = np.array(results_list)
    std = np.std(results_array)
    print(f"Standard deviation in results = {std}")
    print(f"diff of max v min in results = {np.max(results_array) - np.min(results_array)}")
    print(f"Runtime for 100 cases = {runtime}")
        