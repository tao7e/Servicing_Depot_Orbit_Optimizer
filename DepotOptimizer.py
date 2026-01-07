import numpy as np
from scipy.optimize import minimize
from scipy.optimize import direct, differential_evolution
from monte_carlo_simulation_2 import TransferSimulation
import catalog_maker
import time
import matplotlib.pyplot as plt

class DepotOptimizer:
    def __init__(self, ndraws, orbital_data, constraints, optmode):
        # Base configuration
        self.constraints = constraints
        self.ndraws = ndraws
        self.orbital_data = orbital_data
        
        # Determine Simulation Mode
        if 'satellites' in orbital_data:
            self.mode = 'catalog'
        else:
            self.mode = 'ranges'
            self.target_ranges = orbital_data
            
        self.optmode = optmode
        
        # --- OPTIMIZER STATE TRACKING ---
        self.function_eval_count = 0   # Total function calls
        self.solver_iter_count = 0     # Total solver iterations (steps)
        self.best_metric_global = 1e9  # Best valid result seen so far
        
        # History for plotting
        self.history_iterations = []   # X-axis: Iteration number
        self.history_best_values = []  # Y-axis: Best value at that iteration

    def _run_simulation(self, altitude, eccentricity, inclination, raan, argper):
        """
        Helper to run the heavy Monte Carlo sim without code duplication.
        """
        depot_params = {
            'altitude': altitude,
            'eccentricity': eccentricity,     
            'inclination': inclination,     
            'raan': raan,
            'argument_of_periapsis': argper
        }
        
        if self.mode == 'ranges':
            sim_wrapper = TransferSimulation(depot_params, self.target_ranges, 
                                           self.constraints, self.ndraws, fast_mode=True)
        else:
            sim_wrapper = TransferSimulation(depot_params, self.orbital_data, 
                                           self.constraints, self.ndraws, fast_mode=True)
            
        try:
            sim = sim_wrapper.execute()
            times = np.array(sim.outvars['Total Time'].nums)
            valid_times = times[~np.isnan(times)]
            
            success_rate = len(valid_times) / self.ndraws
            if success_rate < 0.1: 
                return 1e9, success_rate, 0, 0 # Penalty

            response_metric = np.percentile(valid_times, 90)
            avg_p = np.nanmean(sim.outvars['Phase Duration'].nums)
            avg_t = np.nanmean(sim.outvars['Transfer Duration'].nums)
            
            delta_v_max = np.nanmax(sim.outvars['Delta V'].nums)
                      
            return response_metric, success_rate, avg_p, avg_t, delta_v_max

        except Exception:
            return 1e9, 0.0, 0, 0

    def objective_function(self, x):
        """
        Objective function called by the solver.
        """
        current_alt = x[0]
        current_ecc = x[1]
        current_inc = x[2]
        current_raan = x[3]
        current_argper = x[4]
        self.function_eval_count += 1

        print(f"\n--- Func Eval {self.function_eval_count} ---")
        print(f"  Testing: Alt={current_alt:.1f} km, Ecc={current_ecc:.2f},")
        print(f"  Inc={current_inc:.2f} deg, RAAN={current_raan:.2f} deg,")
        print(f"  ArgPer={current_argper:.2f} deg")

        metric, success, _, _, delta_v_max = self._run_simulation(current_alt, current_ecc, current_inc, current_raan, current_argper)

        # Update global best if this run was valid and better
        # We track this here because the callback doesn't receive the function value, only 'x'
        if metric < 1e8 and metric < self.best_metric_global:
            self.best_metric_global = metric
        
        if metric >= 1e8:
            print(f"  Result: FAILED (Success rate {success*100:.1f}%)")
        else:
            print(f"  Result: {metric:.2f} Sec (Success {success*100:.0f}%)")
            
        
        delta_v_limit = self.constraints['delta_v_max']#*1.1
        g_deltav = max(0, delta_v_max - delta_v_limit)*1e3
        mu = 4.0
        penalty = mu/2* (g_deltav**2)
        
        metric_with_penalty = metric + penalty
        print(f"  Delta-v max: {delta_v_max} km/s")
        print(f"  Penalty function: {penalty}")
        print(f"  Objective function: {metric_with_penalty}")
        return metric_with_penalty

    def monitor_callback(self, xk, convergence=None):
        """
        Callback function called by Scipy AFTER each iteration step.
        """
        self.solver_iter_count += 1
        
        # Record the state at the end of this iteration
        self.history_iterations.append(self.solver_iter_count)
        
        # Check if we have a valid best score
        if self.best_metric_global < 1e8:
            current_best = self.best_metric_global
            display_str = f"{current_best/3600.0} hours"
        else:
            current_best = None
            display_str = "No valid solution yet"

        self.history_best_values.append(current_best)
        
        print(f"\n>>> END OF ITERATION {self.solver_iter_count} <<<")
        print(f">>> Best Solution So Far: {display_str}")
        print(f"{'='*60}")
        
        # EXPLICITLY return False to tell the optimizer to continue
        return False

    def optimize(self, initial_guess, bounds=None):
        print(f"Starting optimization...")
        
        # Reset counters
        self.function_eval_count = 0
        self.solver_iter_count = 0
        self.best_metric_global = 1e9
        self.history_iterations = []
        self.history_best_values = []
        
        if bounds is None:
            bounds = [(100, 40000), (0.0, 0.9), (-20.0, 20.0), (0.0, 360.0), (0.0, 360.0)]
        
        # Note: We pass 'self.monitor_callback' to the solver
        if self.optmode == 'direct':
            result = direct(
                self.objective_function,
                bounds,
                maxiter=1000,
                callback=self.monitor_callback 
            ) 
        elif self.optmode == 'NelderMead':
            result = minimize(
                self.objective_function,
                bounds=bounds,
                x0=initial_guess,
                method='Nelder-Mead',
                callback=self.monitor_callback, # Called after each simplex update
                options={'disp': True, 'maxiter': 1000, 'xatol': 1e-6} 
            )
        elif self.optmode == 'GA':
            result = differential_evolution(
                self.objective_function, 
                bounds=bounds,
                strategy='best1bin',
                maxiter=1000,
                popsize=10,
                tol=1e-4,
                disp=True,
                #workers = -1,
                callback=self.monitor_callback 
            )
        
        return result

    def plot_convergence(self):
        """
        Plots Solver Iterations vs Best Objective Value.
        """
        if not self.history_iterations:
            print("No iteration history to plot.")
            return

        # Convert to hours for plotting
        y_vals = [v / 3600.0 if v is not None else None for v in self.history_best_values]

        plt.figure(figsize=(10, 6))
        plt.plot(self.history_iterations, y_vals, marker='o', linestyle='-', color='b', linewidth=2)
        
        plt.xlabel("Iteration ($k$)")
        plt.ylabel("Best 90th% Response Time (Hours)")
        plt.grid(True, which='both', linestyle='--', alpha=0.7)
        
        # Add a text annotation for the final value
        if y_vals[-1] is not None:
            plt.annotate(f"{y_vals[-1]:.2f} hrs", 
                         (self.history_iterations[-1], y_vals[-1]),
                         xytext=(10, 10), textcoords='offset points')
            
        plt.tight_layout()
        plt.savefig("convergence1_25000_1.pdf")
        plt.show()
        

    def plot_log_convergence(self):
        """
        Textbook Style Plot: Optimality Gap vs Iteration (Log Y).
        Plots (f(x_k) - f(x*)) where f(x*) is the best value found.
        """
        if not self.history_iterations:
            print("No history to plot.")
            return

        # 1. Determine Relative Optimum (Best value found in entire run)
        valid_values = [v for v in self.history_best_values if v is not None]
        if not valid_values:
            print("No valid solutions found to plot.")
            return
            
        relative_optimum = min(valid_values)
        
        # 2. Calculate Optimality Gap (Delta)
        # We filter out points where Delta <= 0 (which happens when we sit ON the optimum)
        # to avoid log(0) errors.
        iters = []
        deltas = []
        
        for i, val in zip(self.history_iterations, self.history_best_values):
            if val is not None:
                gap = (val - relative_optimum) / 3600.0 # Convert gap to Hours
                if gap > 1e-6: # Only plot if gap is positive (above noise floor)
                    iters.append(i)
                    deltas.append(gap)
        
        # 3. Plotting with Textbook Style
        # Use a context manager to temporarily set font styles
        with plt.rc_context({
            'font.family': 'serif',
            'font.serif': ['Times New Roman'],
            'axes.grid': True,
            'grid.linestyle': '--',
            'grid.alpha': 0.6
        }):
            fig, ax = plt.subplots(figsize=(8, 6))
            
            # Semilogy plot
            ax.semilogy(iters, deltas, 'k-o', markersize=5, linewidth=1.5, label=r'$f(x_k) - f(x^*)$')
            
            ax.set_xlabel("Iteration ($k$)", fontsize=12)
            ax.set_ylabel(r"Error: $f(x_k) - f_{opt}$ (Hours)", fontsize=12)
            
            # Formatting ticks
            ax.tick_params(axis='both', which='major', labelsize=10)
            
            # Annotation
            ax.legend(loc='upper right')
            
            plt.tight_layout()
            plt.savefig("convergence2_25000_1.pdf")
            plt.show()
            

    def plot_porkchop(self, alt_range, inc_range, grid_res=10):
        """
        Generates Heatmap of Altitude vs Inclination.
        """
        print(f"\nGenerating Porkchop Plot ({grid_res}x{grid_res})...")
        
        alts = np.linspace(alt_range[0], alt_range[1], grid_res)
        incs = np.linspace(inc_range[0], inc_range[1], grid_res)
        X, Y = np.meshgrid(alts, incs)
        Z = np.zeros_like(X)
        
        total = grid_res * grid_res
        count = 0
        
        for i in range(grid_res):
            for j in range(grid_res):
                count += 1
                print(f"  Grid Point {count}/{total}...", end="\r")
                metric, _, _, _, _ = self._run_simulation(X[i,j], Y[i,j])
                Z[i, j] = metric / 3600.0 if metric < 1e8 else np.nan

        plt.figure(figsize=(10, 8))
        cp = plt.contour(X, Y, Z, levels=40, cmap='viridis')
        plt.xlabel("Altitude (km)")
        plt.ylabel("Inclination (deg)")
        plt.savefig("porkchop_10_by_10_zoomed_in.pdf")
        plt.show()
        

if __name__ == "__main__":
    target_ranges = {
        'altitude': (35686, 35886),
        'eccentricity': (0.0, 5.01e-2),
        'inclination': (0.0, 28.0),
        'raan': (0, 360),
        'argument_of_periapsis': (0, 360)
    }
    constraints = {
        "delta_v_max": 2.0, 
        "perigee_min": 100.0
    }
    #Range Mode Testing
    '''
    opt = DepotOptimizer(ndraws=100, orbital_data = target_ranges, 
                         constraints = constraints, optmode='NelderMead')
    
    # Run the optimization
    initial_guess = [21000.0, 14.0]
    res = opt.optimize(initial_guess)
    
    print("\n" + "="*40)
    print(f"OPTIMAL DEPOT ALTITUDE: {res.x[0]:.6f} km")
    print(f"OPTIMAL DEPOT ECC: {res.x[1]:.6f} km")
    print(f"OPTIMAL DEPOT Inc: {res.x[2]:.6f} km")
    print(f"OPTIMAL DEPOT RAAN: {res.x[3]:.6f} km")
    print(f"OPTIMAL DEPOT AoP: {res.x[4]:.6f} km")
    print(f"MINIMIZED 90th% TIME: {res.fun/3600:.6f} hours")
    print("="*40)
    '''
    # Optional: Verify result with a high-fidelity (high N) run
    print("\nVerifying with High-Fidelity Monte Carlo...")
    # Re-run simulation logic here with ndraws=1000 using res.x[0]
    
    print("\n=== RUNNING MODE 2: CATALOG ===")
    
    file_name = 'UCS-Sat_Database-US-GEO-only.csv'

    catalog_data = catalog_maker.generate_catalog_from_csv(file_name)
    
    #opt2 = DepotOptimizer(ndraws=1000, orbital_data = catalog_data, 
    #                     constraints = constraints, optmode='GA')
    
    opt2 = DepotOptimizer(ndraws=2000, orbital_data = catalog_data, 
                         constraints = constraints, optmode='NelderMead')
    
    # Run the optimization
    initial_guess = [23748.232957, 0.062528, 0.814731, 27.322264, 128.529985]
    start = time.time()
    res = opt2.optimize(initial_guess)
    
    end = time.time()
    runtime1 = end-start
    

    
    print("\n" + "="*40)
    print(f"OPTIMAL DEPOT ALTITUDE: {res.x[0]} km")
    print(f"OPTIMAL DEPOT Ecc: {res.x[1]} deg")
    print(f"OPTIMAL DEPOT Inc: {res.x[2]} km")
    print(f"OPTIMAL DEPOT RAAN: {res.x[3]} km")
    print(f"OPTIMAL DEPOT AoP: {res.x[4]} km")
    print(f"MINIMIZED 90th% TIME: {res.fun/3600} hours")
    
    print("="*40)
    print(f"Runtime = {runtime1}")
    print("="*40)
    
    # --- PLOT RESULTS ---
    # 1. Convergence Plot
    opt2.plot_convergence()
    
    # 2. Textbook Log-Convergence Plot (Optimality Gap)
    opt2.plot_log_convergence()

    # 3. Textbook Porkchop Plot
        
    # Center the plot around the result found
    best_alt = res.x[0]
    best_inc = res.x[1]
    
    # +/- 5000km and +/- 5 deg
    #alt_bounds = (max(10000, best_alt - 10000), min(40000, best_alt + 10000))
    alt_bounds = (100, 20000)
    inc_bounds = (-5, 5)
    
    #opt2.plot_porkchop(alt_bounds, inc_bounds, grid_res=20)
    #opt2.plot_porkchop(alt_bounds, inc_bounds, grid_res=100)
    
    
    
    