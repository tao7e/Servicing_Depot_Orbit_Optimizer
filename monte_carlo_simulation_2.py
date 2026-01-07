import numpy as np
#import matplotlib.pyplot as plt
import monaco as mc
from scipy.stats import uniform, randint
from CombinedManueverOptimizer import CombinedManueverOptimizer
import catalog_maker
#import time

class TransferSimulation:
    def __init__(self, depot_params, orbital_data, constraints, ndraws=3, fast_mode=False):
        """
        Initialize the Monte Carlo Simulation Wrapper.
        
        Args:
            depot_params (dict): Static depot elements (alt, ecc, inc, raan, argp). 
                                 True Anomaly will be randomized.
            orbital_data (dict): EITHER:
                                 1. {'type': 'ranges', 'altitude': (min, max), ...}
                                 2. {'type': 'catalog', 'satellites': [sat1_dict, sat2_dict, ...]}
            constraints (dict): Constraints passed to the optimizer (delta_v_max, perigee_min).
            ndraws (int): Number of Monte Carlo iterations to run.
            seed (int): Random seed for reproducibility.
            fast_mode (bool): If True, use faster but less accurate inner optimization (for outer loops).
        """
        self.ndraws = ndraws
        self.fast_mode = fast_mode
        self.sim = None
        
        # --- Configuration ---
        self.mu_earth = 398600.4418
        self.constants = {"mu": self.mu_earth}
        self.constraints = constraints
        self.depot_base = depot_params
        self.orbital_data = orbital_data
        
        # Determine Simulation Mode
        if 'satellites' in orbital_data:
            self.mode = 'catalog'
        else:
            self.mode = 'ranges'
            
        print(f"Simulation Mode Detected: {self.mode.upper()}")
        # Pre-instantiate a reusable optimizer
        # (Initialize with dummy constraints/constants, we will overwrite them)
        self.optimizer_instance = CombinedManueverOptimizer(
            self.depot_base, self.depot_base, 
            self.constraints, self.constants, 
            fast_mode=fast_mode
        )

    def preprocess(self, case):
        """
        Extracts random variables and prepares inputs for the run function.
        Handles both 'ranges' (continuous) and 'catalog' (discrete) modes.
        """
        # 1. Common Variable: Depot True Anomaly
        d_ta = case.invals['Depot_TA'].val
        
        # 2. Target Variables
        if self.mode == 'ranges':
            # Extract randomized orbital elements directly
            t_alt = case.invals['Target_Alt'].val
            t_ecc = case.invals['Target_Ecc'].val
            t_inc = case.invals['Target_Inc'].val
            t_raan = case.invals['Target_RAAN'].val
            t_argp = case.invals['Target_ArgP'].val
            t_ta = case.invals['Target_TA'].val
            
        elif self.mode == 'catalog':
            #print("debug 1")
            # Extract random index, Raan, Arg of Peri, and True Anomaly
            sat_idx = case.invals['Satellite_Index'].val
            #print(f"sat index = {sat_idx}")
            t_raan = case.invals['Target_RAAN'].val
            t_argp = case.invals['Target_ArgP'].val
            t_ta = case.invals['Target_TA'].val
            
            #print("debug 2")
            # Lookup the specific satellite from the catalog
            satellite = self.orbital_data['satellites'][int(sat_idx)]
            #print(satellite)
            #print("debug 3")
            # Extract that satellite's fixed parameters
            t_alt = satellite['altitude']
            t_ecc = satellite['eccentricity']
            t_inc = satellite['inclination']
            #print((d_ta, t_alt, t_ecc, t_inc, t_raan, t_argp, t_ta))

        return (d_ta, t_alt, t_ecc, t_inc, t_raan, t_argp, t_ta)

    def run_case(self, d_ta, t_alt, t_ecc, t_inc, t_raan, t_argp, t_ta):
        """
        The core worker function. Runs the optimizer for a single set of parameters.
        (Signature is independent of mode - it always receives resolved elements)
        """
        # Update params instead of new init
        self.optimizer_instance.depot_params = self.depot_base.copy()
        self.optimizer_instance.depot_params['true_anomaly'] = d_ta
        
        self.optimizer_instance.target_params = {
            'altitude': t_alt,
            'eccentricity': t_ecc,
            'inclination': t_inc,
            'raan': t_raan,
            'argument_of_periapsis': t_argp,
            'true_anomaly': t_ta
        }
        
        # Run optimize directly
        t_phase, t_transfer, dv = self.optimizer_instance.optimize(
            phase_bounds=(0, 24*8*3600), #5 days max
        transfer_bounds=(100, 24*8*3600) # 5 days max)
        )
        total_time = t_phase + t_transfer
        return (t_phase, t_transfer, dv, total_time)
        '''
        # 1. Construct the Depot Dictionary
        depot_params = self.depot_base.copy()
        depot_params['true_anomaly'] = d_ta

        # 2. Construct the Target Dictionary
        target_params = {
            'altitude': t_alt,
            'eccentricity': t_ecc,
            'inclination': t_inc,
            'raan': t_raan,
            'argument_of_periapsis': t_argp,
            'true_anomaly': t_ta
        }

        # 3. Run the Optimizer
        try:
            opt = CombinedManueverOptimizer(
                depot_params, 
                target_params, 
                self.constraints, 
                self.constants,
                fast_mode=self.fast_mode  # PERFORMANCE: Use fast mode if requested
            )
            
            # Run optimization (bounds could be parameterized if needed)
            t_phase, t_transfer, dv = opt.optimize(
                phase_bounds=(0, 24*5*3600), #5 days max
                transfer_bounds=(100, 24*5*3600) # 5 days max
            )
            
            total_time = t_phase + t_transfer
            return (t_phase, t_transfer, dv, total_time)
            
        except Exception as e:
            # DEBUG: Print the error so you know why it crashed!
            print(f"Optimizer failed: {e}")
            # Return NaNs if the optimizer fails to converge
            return (np.nan, np.nan, np.nan, np.nan)
        '''

    def postprocess(self, case, t_phase, t_transfer, dv, total_time):
        """
        Saves the results back to the Monaco case object.
        """
        case.addOutVal('Phase Duration', t_phase)
        case.addOutVal('Transfer Duration', t_transfer)
        case.addOutVal('Delta V', dv)
        case.addOutVal('Total Time', total_time)

    def setup_distributions(self):
        """
        Defines the probability distributions for the input variables based on mode.
        """
        if self.sim is None:
            raise ValueError("Simulation object not initialized. Call execute() first.")

        # --- Common Input: Depot Position ---
        self.sim.addInVar(name='Depot_TA', dist=uniform, distkwargs={'loc': 0, 'scale': 360})

        # --- Mode 1: Continuous Ranges ---
        # Helper to add uniform var from (min, max) tuple
        def add_range_var(name, key):
            r_min, r_max = self.orbital_data[key]
            self.sim.addInVar(name=name, dist=uniform, distkwargs={'loc': r_min, 'scale': (r_max - r_min)})

        if self.mode == 'ranges':
            
            add_range_var('Target_Alt', 'altitude')
            add_range_var('Target_Ecc', 'eccentricity')
            add_range_var('Target_Inc', 'inclination')
            add_range_var('Target_RAAN', 'raan')
            add_range_var('Target_ArgP', 'argument_of_periapsis')
            
            # Target True Anomaly is always full 360 unless specified otherwise
            self.sim.addInVar(name='Target_TA', dist=uniform, distkwargs={'loc': 0, 'scale': 360})

        # --- Mode 2: Discrete Catalog Selection ---
        elif self.mode == 'catalog':
            num_sats = len(self.orbital_data['satellites'])
            
            # Discrete selection of a satellite index
            # randint is low inclusive, high exclusive [low, high)
            self.sim.addInVar(name='Satellite_Index', dist=randint, distkwargs={'low': 0, 'high': num_sats})
            
            # Add random Raan and Arg of Peri
            self.sim.addInVar(name='Target_RAAN', dist=uniform, distkwargs={'loc': 0, 'scale': 360})
            self.sim.addInVar(name='Target_ArgP', dist=uniform, distkwargs={'loc': 0, 'scale': 360})
            
            # Random True Anomaly for that satellite
            self.sim.addInVar(name='Target_TA', dist=uniform, distkwargs={'loc': 0, 'scale': 360})

    def execute(self):
        """
        Sets up and runs the Monte Carlo simulation.
        """
        print(f"Initializing Simulation ({self.mode} mode) with {self.ndraws} draws...")
        
        # Initialize Monaco Sim
        self.sim = mc.Sim(
            name="Depot_Transfer_Analysis", 
            ndraws=self.ndraws, 
            fcns={
                'preprocess': self.preprocess,
                'run': self.run_case,
                'postprocess': self.postprocess
            },
            singlethreaded=False,            # Enable parallel processing
            usedask=False                   # Use multiprocessing instead of Dask

        )

        # Setup Inputs
        self.setup_distributions()

        # Run
        #print("Running Simulation...")
        self.sim.runSim()
        #print("Simulation Complete.")
        
        return self.sim

    def analyze(self):
        """
        Generates plots and prints basic statistics.
        """
        if self.sim is None:
            print("No results to analyze. Run execute() first.")
            return

        # Generate Monaco Report
        self.sim.plot()

        # Print quick stats to console
        dvs = self.sim.outvars['Delta V'].nums
        ts = self.sim.outvars['Total Time'].nums
        #valid_dvs = dvs[~np.isnan(dvs)] # Filter out failures
        valid_dvs = dvs
        #95th percentile for time
        t_95th = np.percentile(ts, 95)
        t_90th = np.percentile(ts, 90)
        t_75th = np.percentile(ts, 75)
        
        print("\n--- Results Summary ---")
        print(f"Successful Runs: {len(valid_dvs)}/{self.ndraws}")
        if len(valid_dvs) > 0:
            print(f"Average Delta V: {np.mean(valid_dvs):.4f} km/s")
            print(f"Max Delta V:     {np.max(valid_dvs):.4f} km/s")
            print(f"Min Delta V:     {np.min(valid_dvs):.4f} km/s")
            print(f"Average Total Time: {np.mean(ts)/3600:.4f} hr")
            print(f"Max Total Time:     {np.max(ts)/3600:.4f} hr")
            print(f"Min Total Time:     {np.min(ts)/3600:.4f} hr") 
            print(f"95th Percentile Total Time:     {t_95th/3600:.4f} hr") 
            print(f"90th Percentile Total Time:     {t_90th/3600:.4f} hr")
            print(f"75th Percentile Total Time:     {t_75th/3600:.4f} hr") 
            

if __name__ == "__main__":
    # --- Example Usage ---
    
    # Common Depot (MEO parking orbit)
    depot1 = {
        'altitude': 23000,
        'eccentricity': 0.0,
        'inclination': 0.0,
        'raan': 0.0,
        'argument_of_periapsis': 0.0
    }
    depot2 = {
        'altitude': 25000,
        'eccentricity': 0.0,
        'inclination': 0.0,
        'raan': 0.0,
        'argument_of_periapsis': 0.0
    }
    depot3 = {
        'altitude': 26000,
        'eccentricity': 0.0,
        'inclination': 0.0,
        'raan': 0.0,
        'argument_of_periapsis': 0.0
    }
    depot4 = {
        'altitude': 27000,
        'eccentricity': 0.0,
        'inclination': 0.0,
        'raan': 0.0,
        'argument_of_periapsis': 0.0
    }
    depot5 = {
        'altitude': 23748.23296,
        'eccentricity': 0.062528,
        'inclination': 0.814731,
        'raan': 27.322264,
        'argument_of_periapsis': 128.529985
    }
    
    # Common Constraints
    constraints = {
        "delta_v_max": 2.0, # Base don Firfly's Elykra bus, 100kg pyld 1.4 km/s delta-v   (wow)
        "perigee_min": 100.0
    }

    print("\n=== RUNNING MODE 1: RANGES for GEO ===")
    '''
    ranges_data = {
        'altitude': (35686, 35886),
        'eccentricity': (0.0, 0.84),
        'inclination': (0.0, 1.0),
        'raan': (0, 360),
        'argument_of_periapsis': (0, 360)
    }
    
    print("LEO Depot, 200 km alt.")
    sim1 = TransferSimulation(depot1, ranges_data, constraints, ndraws=2000)
    sim1.execute()
    
    
    print("MEO Depot, 2000 km alt.")
    sim2 = TransferSimulation(depot2, ranges_data, constraints, ndraws=2000)
    sim2.execute()
    
    print("High MEO Depot, 20000 km alt.")
    sim3 = TransferSimulation(depot3, ranges_data, constraints, ndraws=2000)
    sim3.execute()
    
    
    sim4 = TransferSimulation(depot4, ranges_data, constraints, ndraws=2000)
    sim4.execute()
    
    
# %%
    sim5 = TransferSimulation(depot5, ranges_data, constraints, ndraws=10000)
    sim5.execute()
    print("Depot 1")
    sim1.analyze()
    print("Depot 2")
    sim2.analyze()
    print("Depot 3")
    sim3.analyze()
    print("Depot 4")
    sim4.analyze()
    print("Depot 5")
    sim5.analyze()
    '''
    

    print("\n=== RUNNING MODE 2: CATALOG ===")
    catalog_data = {
        'satellites': [
            {'name': 'Sat A', 'altitude': 35876, 'eccentricity': 0.001, 'inclination': 0.1},
            {'name': 'Sat B', 'altitude': 35876, 'eccentricity': 0.02, 'inclination': 5.0},
            {'name': 'Sat C', 'altitude': 35876, 'eccentricity': 0.05, 'inclination': 0.01},
            {'name': 'Sat D', 'altitude': 35876, 'eccentricity': 0.002, 'inclination': 15.0},
            {'name': 'Sat E', 'altitude': 35876, 'eccentricity': 0.0, 'inclination': 28.},
            {'name': 'USA 311', 'altitude': 35876, 'eccentricity': 0.00118708452041785, 'inclination': 0.},
            {'name': 'USA 139', 'altitude': 35876, 'eccentricity': 00.00537283692906195, 'inclination': 7.72},
            {'name': 'USA 171', 'altitude': 35876, 'eccentricity': 4.68E-03, 'inclination': 3.2},
        ]
    }
    catalog_data = {
        'satellites': [{'name': 'USA 311', 'altitude': 35750.0, 'eccentricity': 0.00119, 'inclination': 0.0},
                       {'name': 'USA 139', 'altitude': 35786.5, 'eccentricity': 0.00537, 'inclination': 7.72},
                       {'name': 'USA 171', 'altitude': 35786.5, 'eccentricity': 0.00468, 'inclination': 3.2}, 
                       {'name': 'USA 202', 'altitude': 35825.5, 'eccentricity': 0.00264, 'inclination': 2.89}, 
                       {'name': 'USA 223', 'altitude': 35500.0, 'eccentricity': 0.0, 'inclination': 0.0}, 
                       {'name': 'USA 237', 'altitude': 35788.0, 'eccentricity': 0.000403, 'inclination': 0.0}, 
                       {'name': 'USA 268', 'altitude': 35758.0, 'eccentricity': 0.00344, 'inclination': 7.51}, 
                       {'name': 'USA 288', 'altitude': 35785.5, 'eccentricity': 0.000107, 'inclination': 0.05}, 
                       {'name': 'USA 292', 'altitude': 35795.0, 'eccentricity': 0.000356, 'inclination': 6.4}, 
                       {'name': 'USA 298', 'altitude': 35780.0, 'eccentricity': 0.0, 'inclination': 0.0}, 
                       {'name': 'USA 235', 'altitude': 35786.5, 'eccentricity': 0.000344, 'inclination': 2.34}, 
                       {'name': 'AMC-11', 'altitude': 35785.5, 'eccentricity': 0.000273, 'inclination': 0.04}, {'name': 'AMC-15', 'altitude': 35786.0, 'eccentricity': 0.000213, 'inclination': 0.04}, {'name': 'AMC-18', 'altitude': 35786.5, 'eccentricity': 0.00032, 'inclination': 0.06}, {'name': 'AMC-6', 'altitude': 35786.5, 'eccentricity': 0.000202, 'inclination': 0.05}, {'name': 'AsiaStar', 'altitude': 35787.0, 'eccentricity': 0.000332, 'inclination': 0.02}, {'name': 'AT&T T16', 'altitude': 36205.0, 'eccentricity': 0.013, 'inclination': 0.02}, {'name': 'USA 283', 'altitude': 35786.5, 'eccentricity': 0.000937, 'inclination': 0.0}, {'name': 'USA 342', 'altitude': 35786.5, 'eccentricity': 3.56e-05, 'inclination': 0.05}, {'name': 'USA 257', 'altitude': 35795.0, 'eccentricity': 0.0014, 'inclination': 0.04}, {'name': 'DirecTV-10', 'altitude': 35786.5, 'eccentricity': 3.56e-05, 'inclination': 0.04}, {'name': 'DirecTV-11', 'altitude': 35786.0, 'eccentricity': 0.0, 'inclination': 0.03}, {'name': 'DirecTV-12', 'altitude': 35785.5, 'eccentricity': 1.19e-05, 'inclination': 0.09}, {'name': 'DirecTV-14', 'altitude': 35931.5, 'eccentricity': 3.55e-05, 'inclination': 0.02}, {'name': 'DirecTV-5', 'altitude': 35786.0, 'eccentricity': 0.000308, 'inclination': 0.07}, {'name': 'DirecTV-8', 'altitude': 35786.5, 'eccentricity': 0.000225, 'inclination': 0.02}, {'name': 'DirecTV-9S', 'altitude': 35786.0, 'eccentricity': 0.000285, 'inclination': 0.03}, {'name': 'USA 167', 'altitude': 35786.5, 'eccentricity': 0.000368, 'inclination': 0.03}, {'name': 'USA 170', 'altitude': 35787.0, 'eccentricity': 0.00064, 'inclination': 0.05}, {'name': 'USA 135', 'altitude': 35787.0, 'eccentricity': 0.000712, 'inclination': 2.54}, {'name': 'USA 153', 'altitude': 35786.5, 'eccentricity': 0.000297, 'inclination': 0.04}, {'name': 'USA 113', 'altitude': 35784.0, 'eccentricity': 0.0, 'inclination': 0.0}, {'name': 'USA 148', 'altitude': 35787.0, 'eccentricity': 0.00192, 'inclination': 0.01}, {'name': 'USA 149', 'altitude': 35903.0, 'eccentricity': 0.000142, 'inclination': 4.08}, {'name': 'USA 159', 'altitude': 35787.5, 'eccentricity': 0.000534, 'inclination': 3.68}, {'name': 'USA 176', 'altitude': 35786.5, 'eccentricity': 0.00108, 'inclination': 1.41}, {'name': 'Eagle-1', 'altitude': 35786.0, 'eccentricity': 0.000213, 'inclination': 0.02}, {'name': 'Echostar 10', 'altitude': 35786.0, 'eccentricity': 0.000142, 'inclination': 0.06}, {'name': 'Echostar 11', 'altitude': 35785.5, 'eccentricity': 0.000178, 'inclination': 0.03}, {'name': 'Echostar 14', 'altitude': 35787.0, 'eccentricity': 4.74e-05, 'inclination': 0.05}, {'name': 'Echostar 15', 'altitude': 35796.0, 'eccentricity': 0.000166, 'inclination': 0.07}, {'name': 'Echostar 16', 'altitude': 35786.0, 'eccentricity': 0.000237, 'inclination': 0.05}, {'name': 'Echostar 17', 'altitude': 35787.5, 'eccentricity': 0.000154, 'inclination': 0.01}, {'name': 'Echostar 18', 'altitude': 35740.0, 'eccentricity': 0.00114, 'inclination': 0.08}, {'name': 'Echostar 19', 'altitude': 35783.5, 'eccentricity': 0.000297, 'inclination': 0.2}, {'name': 'Echostar 23', 'altitude': 35794.5, 'eccentricity': 0.000202, 'inclination': 0.0}, {'name': 'Echostar 7 ', 'altitude': 35785.5, 'eccentricity': 8.3e-05, 'inclination': 0.01}, {'name': 'Echostar 9/Galaxy 23', 'altitude': 35786.0, 'eccentricity': 0.000261, 'inclination': 0.01}, {'name': 'Echostar G1', 'altitude': 35786.0, 'eccentricity': 0.000308, 'inclination': 5.73}, {'name': '286', 'altitude': 35275.0, 'eccentricity': 0.000744, 'inclination': 1.95}, {'name': 'USA 46', 'altitude': 35787.0, 'eccentricity': 0.000996, 'inclination': 8.97}, {'name': 'Galaxy-11', 'altitude': 35790.0, 'eccentricity': 0.000119, 'inclination': 0.05}, {'name': 'Galaxy-12', 'altitude': 35785.5, 'eccentricity': 0.000249, 'inclination': 0.05}, {'name': 'Galaxy-13', 'altitude': 35785.5, 'eccentricity': 0.000107, 'inclination': 0.01}, {'name': 'Galaxy-14', 'altitude': 35785.5, 'eccentricity': 0.000225, 'inclination': 0.01}, {'name': 'Galaxy-15', 'altitude': 35785.5, 'eccentricity': 0.000225, 'inclination': 0.06}, {'name': 'Galaxy-16', 'altitude': 35786.5, 'eccentricity': 0.000273, 'inclination': 0.01}, {'name': 'Galaxy-17', 'altitude': 35786.5, 'eccentricity': 0.000297, 'inclination': 0.02}, {'name': 'Galaxy-18', 'altitude': 35786.0, 'eccentricity': 0.000285, 'inclination': 0.02}, {'name': 'Galaxy-19', 'altitude': 35786.0, 'eccentricity': 0.000237, 'inclination': 0.05}, {'name': 'Galaxy-25', 'altitude': 35786.0, 'eccentricity': 0.000356, 'inclination': 0.03}, {'name': 'Galaxy-28', 'altitude': 35786.5, 'eccentricity': 0.000273, 'inclination': 0.01}, {'name': 'Galaxy-30', 'altitude': 35525.5, 'eccentricity': 5.97e-05, 'inclination': 0.01}, {'name': 'Galaxy-3C', 'altitude': 35786.0, 'eccentricity': 4.74e-05, 'inclination': 0.01}, {'name': 'GOES-13', 'altitude': 35784.5, 'eccentricity': 0.000391, 'inclination': 0.28}, {'name': 'GOES-14', 'altitude': 35170.0, 'eccentricity': 0.0, 'inclination': 0.0}, {'name': 'GOES-15', 'altitude': 35787.0, 'eccentricity': 2.37e-05, 'inclination': 0.42}, {'name': 'GOES-R', 'altitude': 35792.5, 'eccentricity': 5.93e-05, 'inclination': 0.0}, {'name': 'GOES-S', 'altitude': 35786.5, 'eccentricity': 0.000202, 'inclination': 0.0}, {'name': 'GSAT-24', 'altitude': 35791.5, 'eccentricity': 0.000913, 'inclination': 0.0}, {'name': 'USA 254', 'altitude': 35829.0, 'eccentricity': 7.11e-05, 'inclination': 0.02}, {'name': 'USA 270', 'altitude': 35784.5, 'eccentricity': 0.000842, 'inclination': 0.03}, {'name': 'USA 271', 'altitude': 35834.0, 'eccentricity': 0.00154, 'inclination': 0.01}, {'name': 'Horizons 2', 'altitude': 35786.5, 'eccentricity': 0.000225, 'inclination': 0.0}, {'name': 'Intelsat 10', 'altitude': 35786.0, 'eccentricity': 0.000237, 'inclination': 0.04}, {'name': 'Intelsat 10-02', 'altitude': 35786.0, 'eccentricity': 7.12e-05, 'inclination': 0.02}, {'name': 'Intelsat 11', 'altitude': 35786.5, 'eccentricity': 0.000202, 'inclination': 0.03}, {'name': 'Intelsat 14', 'altitude': 35785.5, 'eccentricity': 0.000344, 'inclination': 0.02}, {'name': 'Intelsat 15', 'altitude': 35787.0, 'eccentricity': 0.000261, 'inclination': 0.05}, {'name': 'Intelsat 16', 'altitude': 35787.0, 'eccentricity': 9.49e-05, 'inclination': 0.07}, {'name': 'Intelsat 17', 'altitude': 35787.0, 'eccentricity': 0.000403, 'inclination': 0.03}, {'name': 'Intelsat 18', 'altitude': 35786.0, 'eccentricity': 0.000261, 'inclination': 0.01}, {'name': 'Intelsat 19', 'altitude': 35784.5, 'eccentricity': 0.000391, 'inclination': 0.13}, {'name': 'Intelsat 1R', 'altitude': 35786.5, 'eccentricity': 3.56e-05, 'inclination': 0.06}, {'name': 'Intelsat 20', 'altitude': 35785.0, 'eccentricity': 0.000119, 'inclination': 0.02}, {'name': 'Intelsat 21', 'altitude': 35792.5, 'eccentricity': 0.000439, 'inclination': 0.06}, {'name': 'Intelsat 22', 'altitude': 35786.5, 'eccentricity': 0.00013, 'inclination': 0.03}, {'name': 'Intelsat 5', 'altitude': 35786.0, 'eccentricity': 0.000285, 'inclination': 0.03}, {'name': 'Intelsat 9', 'altitude': 35787.0, 'eccentricity': 0.000119, 'inclination': 0.01}, {'name': 'Intelsat 901', 'altitude': 35786.5, 'eccentricity': 0.000273, 'inclination': 0.01}, {'name': 'Intelsat 902', 'altitude': 35786.0, 'eccentricity': 0.000261, 'inclination': 0.02}, {'name': 'Intelsat 904', 'altitude': 35785.5, 'eccentricity': 8.3e-05, 'inclination': 0.01}, {'name': 'Intelsat 905', 'altitude': 35786.5, 'eccentricity': 0.000439, 'inclination': 0.01}, {'name': 'Intelsat 906', 'altitude': 35785.5, 'eccentricity': 0.000249, 'inclination': 0.01}, {'name': 'LDPE-3', 'altitude': 35683.5, 'eccentricity': 0.00025, 'inclination': 0.06}, {'name': 'Measat 3D', 'altitude': 35786.0, 'eccentricity': 2.37e-05, 'inclination': 0.05}, {'name': '105', 'altitude': 35787.0, 'eccentricity': 0.00448, 'inclination': 5.1}, {'name': '118', 'altitude': 35787.0, 'eccentricity': 0.0501, 'inclination': 7.33}, {'name': '250', 'altitude': 35500.0, 'eccentricity': 0.0, 'inclination': 7.0}, {'name': 'MEV-1', 'altitude': 36000.0, 'eccentricity': 0.0, 'inclination': 1.5}, {'name': 'MEV-2', 'altitude': 35786.0, 'eccentricity': 7.12e-05, 'inclination': 1.5}, {'name': '99', 'altitude': 35786.5, 'eccentricity': 0.000771, 'inclination': 5.99}, {'name': '157', 'altitude': 35766.0, 'eccentricity': 4.75e-05, 'inclination': 4.5}, {'name': '164', 'altitude': 35786.5, 'eccentricity': 0.000795, 'inclination': 3.45}, {'name': '169', 'altitude': 35787.0, 'eccentricity': 0.000451, 'inclination': 0.82}, {'name': 'MSAT 2', 'altitude': 35786.0, 'eccentricity': 0.000237, 'inclination': 4.02}, {'name': 'MUOS-1', 'altitude': 35787.5, 'eccentricity': 0.00518, 'inclination': 3.73}, {'name': 'MUOS-2', 'altitude': 35786.5, 'eccentricity': 0.00561, 'inclination': 4.11}, {'name': 'MUOS-3', 'altitude': 35787.0, 'eccentricity': 0.00501, 'inclination': 4.57}, {'name': 'MUOS-4', 'altitude': 35786.5, 'eccentricity': 0.00499, 'inclination': 4.8}, {'name': 'MUOS-5', 'altitude': 35787.0, 'eccentricity': 0.00501, 'inclination': 4.5}, {'name': 'Nilesat 301', 'altitude': 35786.0, 'eccentricity': 0.000332, 'inclination': 0.02}, {'name': 'NSS-10', 'altitude': 35786.5, 'eccentricity': 0.000202, 'inclination': 0.02}, {'name': 'NSS-11', 'altitude': 35787.0, 'eccentricity': 0.000261, 'inclination': 0.07}, {'name': '207', 'altitude': 35786.5, 'eccentricity': 1.19e-05, 'inclination': 0.03}, {'name': 'USA 230', 'altitude': 35786.5, 'eccentricity': 0.000202, 'inclination': 6.45}, {'name': 'USA 241', 'altitude': 35780.0, 'eccentricity': 0.000237, 'inclination': 6.45}, {'name': 'USA 273', 'altitude': 35782.0, 'eccentricity': 7.12e-05, 'inclination': 5.9}, {'name': 'USA 282', 'altitude': 35786.5, 'eccentricity': 0.000676, 'inclination': 6.3}, {'name': 'USA 315', 'altitude': 35787.5, 'eccentricity': 0.000225, 'inclination': 7.9}, {'name': 'USA 336', 'altitude': 35785.0, 'eccentricity': 0.000285, 'inclination': 6.5}, {'name': 'SDO', 'altitude': 35785.0, 'eccentricity': 0.000142, 'inclination': 28.0}, {'name': 'USA 227', 'altitude': 35786.5, 'eccentricity': 0.000391, 'inclination': 4.7}, {'name': 'USA 236', 'altitude': 35788.0, 'eccentricity': 0.000403, 'inclination': 3.8}, {'name': 'USA 252', 'altitude': 35500.0, 'eccentricity': 0.0, 'inclination': 4.0}, {'name': 'USA 269', 'altitude': 35786.5, 'eccentricity': 0.000225, 'inclination': 4.92}, {'name': 'USA 279', 'altitude': 35794.0, 'eccentricity': 0.00019, 'inclination': 4.9}, {'name': 'SES-1', 'altitude': 35787.0, 'eccentricity': 0.000142, 'inclination': 0.05}, {'name': 'SES-10', 'altitude': 35788.0, 'eccentricity': 0.000261, 'inclination': 0.0}, {'name': 'SES-22', 'altitude': 35729.0, 'eccentricity': 2.38e-05, 'inclination': 0.05}, {'name': 'Sirius FM-5', 'altitude': 35786.0, 'eccentricity': 0.000285, 'inclination': 0.0}, {'name': 'Sirius FM-6', 'altitude': 35788.0, 'eccentricity': 7.12e-05, 'inclination': 0.08}, {'name': 'Sirius XM-3', 'altitude': 35786.0, 'eccentricity': 9.49e-05, 'inclination': 0.01}, {'name': 'Sirius XM-4', 'altitude': 35785.5, 'eccentricity': 3.56e-05, 'inclination': 0.01}, {'name': 'Sirius XM-5', 'altitude': 35787.0, 'eccentricity': 0.00019, 'inclination': 0.03}, {'name': 'SkyTerra 1', 'altitude': 35786.5, 'eccentricity': 0.000107, 'inclination': 6.06}, {'name': 'Spaceway 3', 'altitude': 35786.0, 'eccentricity': 2.37e-05, 'inclination': 0.06}, {'name': 'Spaceway F2', 'altitude': 35786.0, 'eccentricity': 2.37e-05, 'inclination': 0.04}, {'name': 'TDRS-10', 'altitude': 35785.0, 'eccentricity': 0.000403, 'inclination': 1.64}, {'name': 'TDRS-11', 'altitude': 35788.0, 'eccentricity': 0.00133, 'inclination': 7.0}, {'name': 'TDRS-12', 'altitude': 35782.5, 'eccentricity': 5.93e-05, 'inclination': 6.99}, {'name': 'TDRS-13', 'altitude': 35784.0, 'eccentricity': 0.000688, 'inclination': 0.0}, {'name': 'TDRS-3', 'altitude': 35785.5, 'eccentricity': 0.00219, 'inclination': 11.53}, {'name': 'TDRS-5', 'altitude': 35784.5, 'eccentricity': 0.000273, 'inclination': 9.4}, {'name': 'TDRS-6', 'altitude': 35780.0, 'eccentricity': 0.000166, 'inclination': 8.74}, {'name': 'TDRS-7', 'altitude': 35785.0, 'eccentricity': 0.000427, 'inclination': 10.6}, {'name': 'TDRS-8', 'altitude': 35788.0, 'eccentricity': 0.000474, 'inclination': 0.9}, {'name': 'TDRS-9', 'altitude': 35788.5, 'eccentricity': 0.000486, 'inclination': 0.02}, {'name': 'TerraStar 1', 'altitude': 35787.0, 'eccentricity': 9.49e-05, 'inclination': 5.94}, {'name': 'TianLian 2-03', 'altitude': 35787.5, 'eccentricity': 0.000249, 'inclination': 2.95}, {'name': 'USA 146', 'altitude': 35786.0, 'eccentricity': 0.00114, 'inclination': 1.97}, {'name': 'USA 174', 'altitude': 35786.5, 'eccentricity': 1.19e-05, 'inclination': 2.16}, {'name': 'USA 95', 'altitude': 35786.5, 'eccentricity': 0.000486, 'inclination': 8.27}, {'name': 'USA 108', 'altitude': 35769.0, 'eccentricity': 0.000142, 'inclination': 3.34}, {'name': 'USA 138', 'altitude': 35783.0, 'eccentricity': 0.000261, 'inclination': 5.24}, {'name': 'USSF 12 Ring', 'altitude': 36245.0, 'eccentricity': 0.00183, 'inclination': 0.0}, {'name': 'ViaSat-1', 'altitude': 35785.5, 'eccentricity': 0.000249, 'inclination': 0.04}, {'name': 'USA 195', 'altitude': 35786.5, 'eccentricity': 8.3e-05, 'inclination': 0.0}, {'name': 'USA 291', 'altitude': 35780.0, 'eccentricity': 0.000356, 'inclination': 0.0}, {'name': 'USA 204', 'altitude': 35786.5, 'eccentricity': 1.19e-05, 'inclination': 0.03}, {'name': 'USA 211', 'altitude': 35785.5, 'eccentricity': 1.19e-05, 'inclination': 0.0}, {'name': 'USA 233', 'altitude': 35785.5, 'eccentricity': 1.19e-05, 'inclination': 0.01}, {'name': 'USA 243', 'altitude': 35761.5, 'eccentricity': 0.000534, 'inclination': 0.0}, {'name': 'USA 244', 'altitude': 35786.5, 'eccentricity': 0.000344, 'inclination': 0.0}, {'name': 'USA 263', 'altitude': 35786.5, 'eccentricity': 0.000344, 'inclination': 0.0}, {'name': 'USA 272', 'altitude': 35770.0, 'eccentricity': 0.0, 'inclination': 0.0}, {'name': 'USA 275', 'altitude': 35786.5, 'eccentricity': 0.000344, 'inclination': 0.0}, {'name': 'WildBlue 1', 'altitude': 35786.0, 'eccentricity': 0.000237, 'inclination': 0.01}, {'name': 'XTAR-EUR', 'altitude': 35785.0, 'eccentricity': 0.000166, 'inclination': 0.1}]
    }
    
    file_name = 'UCS-Sat_Database-US-GEO-only.csv'

    catalog_data = catalog_maker.generate_catalog_from_csv(file_name)
    
    sim2 = TransferSimulation(depot5, catalog_data, constraints, ndraws=10000)
    sim2.execute()
    sim2.analyze()
    