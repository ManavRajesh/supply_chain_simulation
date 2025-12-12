import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import copy
from scipy import stats


print("--- Phase 2 (Corrected): Loading Real Data ---")

# Reproducibility
SEED = 42
rng = np.random.default_rng(SEED)


# --- 1. Load all key CSV files ---
try:
    nodes_df = pd.read_csv("supply_chain_nodes.csv")
    transitions_df = pd.read_csv("hazard_transition_matrix.csv")
    transport_df = pd.read_csv("transportation_times.csv")
    hazard_delay_df = pd.read_csv("hazard_delay.csv")
    print("All necessary CSV files loaded successfully.")
except Exception as e:
    print(f"Error loading files: {e}")
    # In a real app, we'd exit here

# --- 2. Process DataFrames to Build Our "World" ---
# Filter nodes by Node_ID prefix
warehouses_df = nodes_df[nodes_df['Node_ID'].str.startswith('W')].reset_index(drop=True)
dcs_df = nodes_df[nodes_df['Node_ID'].str.startswith('DC')].reset_index(drop=True)
customers_df = nodes_df[nodes_df['Node_ID'].str.startswith('C')].reset_index(drop=True)

# Add simulation-specific columns to dcs_df
dcs_df['full_capacity'] = dcs_df['Capacity']
dcs_df['inventory'] = dcs_df['Capacity'] * 0.75 # Start at 75% inventory

# Add simulation-specific columns to customers_df
customers_df['avg_daily_demand'] = customers_df['Demand']

# Filter transport links by type
initial_linkages_df = transport_df[transport_df['Edge_Type'] == 'DC->C'].reset_index(drop=True)
warehouse_linkages_df = transport_df[transport_df['Edge_Type'] == 'W->DC'].reset_index(drop=True)

print("--- DCs Table (Corrected) ---")
print(dcs_df.head())

print("--- Customers Table (Corrected) ---")
print(customers_df.head())

print("--- Phase 2 Complete ---")


# --- Phase 3 (New): Modeling the Disaster ---
print("\n--- Phase 3 (New): Modeling the Disaster ---")

# Create fast lookup dictionaries from the hazard DataFrames
transitions_df.set_index('Region', inplace=True)
transition_probs = transitions_df.to_dict(orient='index')
print("Hazard transition probabilities loaded.")

hazard_delay_df.set_index('DC_ID', inplace=True)
dc_hazard_info = hazard_delay_df.to_dict(orient='index')
print("DC hazard & delay info loaded.")

# Define the two possible disaster states
states = ['Low', 'High']

def get_next_disaster_state(current_state, region):
    """
    Determines the next day's disaster state for a specific REGION
    based on the loaded transition probability matrix.
    """
    try:
        # Get the row of probabilities for this region
        probs = transition_probs[region]
        
        # Select the correct probability pair based on the current state
        if current_state == 'Low':
            p = [probs['p11_to_low'], probs['p12_to_high']]
        else: # current_state == 'High'
            p = [probs['p21_to_low'], probs['p22_to_high']]
            
        return np.random.choice(states, p=p)
    except KeyError:
        # Failsafe for a region not in our matrix
        return 'Low'

def get_customer_travel_time(link_row, current_hazard_state):
    """
    Gets the travel time from a DC to a Customer based on the hazard.
    """
    if current_hazard_state == 'High':
        return link_row['Travel_Time_High_hr']
    else: # 'Low'
        return link_row['Travel_Time_Low_hr']

def get_dc_resupply_delay(dc_id, current_hazard_state):
    """
    Gets the resupply delay (in days) for a DC based on the hazard.
    """
    try:
        # Get the pre-loaded info for this DC
        info = dc_hazard_info[dc_id]
        base_delay = info['Delay_Days']
        
        # Simple model: High hazard triples the base delay
        return base_delay * 3 if current_hazard_state == 'High' else base_delay
    except KeyError:
        # Failsafe for DCs not in hazard_delay.csv
        return 3.0 if current_hazard_state == 'High' else 1.0

print("Disaster functions created.")
print("--- Phase 3 Complete ---")


# --- Phase 4 (Corrected): Defining the Emergency Strategies ---
print("\n--- Phase 4 (Corrected): Defining the Emergency Strategies ---")

# Define the disruption scenario from the paper
DISRUPTED_DC = 'DC4'

# Get all customers affected by the disruption
affected_customers_df = initial_linkages_df[
    initial_linkages_df['From_Node'] == DISRUPTED_DC
]
affected_customers_list = affected_customers_df['To_Node'].tolist()
total_affected = len(affected_customers_list)

print(f"Disaster Scenario: '{DISRUPTED_DC}' is destroyed, affecting {total_affected} customers.")

# --- Policy A: "Don't Build a New DC" ---
# Re-route all affected customers based on the paper's 5:8 ratio
policy_A_df = copy.deepcopy(initial_linkages_df)

num_to_DC2 = round(total_affected * (5 / 13))
num_to_DC3 = total_affected - num_to_DC2

# Get the lists of customer IDs for rerouting
customers_to_DC2 = affected_customers_list[:num_to_DC2]
customers_to_DC3 = affected_customers_list[num_to_DC2:]

# Apply the rerouting to the Policy A DataFrame
policy_A_df.loc[policy_A_df['To_Node'].isin(customers_to_DC2), 'From_Node'] = 'DC2'
policy_A_df.loc[policy_A_df['To_Node'].isin(customers_to_DC3), 'From_Node'] = 'DC3'

print(f"\nPolicy A (Don't Build): Rerouting {len(customers_to_DC2)} to DC2 and {len(customers_to_DC3)} to DC3.")

# --- Policy B: "Build a New DC" ---
# Use 'DC5' as our "alternative" DC because it's real and has 'Low' hazard
policy_B_df = copy.deepcopy(initial_linkages_df)
NEW_DC_ID = 'DC5' 

# Reroute all affected customers based on the paper's 2:3:8 ratio
num_to_DC2_b = round(total_affected * (2 / 13))
num_to_DC3_b = round(total_affected * (3 / 13))
num_to_NewDC = total_affected - num_to_DC2_b - num_to_DC3_b

# Get the lists of customer IDs for rerouting
customers_to_DC2_b = affected_customers_list[:num_to_DC2_b]
customers_to_DC3_b = affected_customers_list[num_to_DC2_b : num_to_DC2_b + num_to_DC3_b]
customers_to_NewDC = affected_customers_list[num_to_DC2_b + num_to_DC3_b:]

# Apply the rerouting to the Policy B DataFrame
policy_B_df.loc[policy_B_df['To_Node'].isin(customers_to_DC2_b), 'From_Node'] = 'DC2'
policy_B_df.loc[policy_B_df['To_Node'].isin(customers_to_DC3_b), 'From_Node'] = 'DC3'
policy_B_df.loc[policy_B_df['To_Node'].isin(customers_to_NewDC), 'From_Node'] = NEW_DC_ID

print(f"\nPolicy B (Build New DC): Using '{NEW_DC_ID}' as the alternative DC.")
print(f"Rerouting {len(customers_to_DC2_b)} to DC2, {len(customers_to_DC3_b)} to DC3, and {len(customers_to_NewDC)} to '{NEW_DC_ID}'.")

print("\n--- Phase 4 Complete ---")


# --- Phase 5 (New): Building the Simulation Engine ---
print("\n--- Phase 5 (New): Building the Simulation Engine ---")

# Define simulation parameters
SIMULATION_DAYS = 100
LOW_STOCK_THRESHOLD = 0.25 # 25% of capacity

def run_simulation(policy_linkages_df, sim_dcs_df, sim_customers_df, 
                   sim_warehouse_links_df, policy_name, disrupted_dc_id):
    """
    Runs a full, data-driven simulation for a given policy.
    """
    print(f"--- Running Simulation for: {policy_name} ---")
    
    # --- 1. INITIALIZE SIMULATION ---
    total_demand_all = 0
    total_met_all = 0

    
    # This list will store the final [0.0 ... 1.0] service level for each day
    daily_service_level_history = []
    
    # This tracks pending resupply orders from warehouses
    # Format: {'dc_id': 'DC1', 'amount': 1000, 'days_left': 2.5}
    pending_deliveries = []
    
    # This tracks the hazard state for *each* region, independently
    all_regions = set(sim_dcs_df['Region'].unique()) | set(sim_customers_df['Region'].unique())
    regional_hazard_states = {region: 'Low' for region in all_regions if pd.notna(region)}

    # --- 2. RUN THE DAILY LOOP ---
    for day in range(1, SIMULATION_DAYS + 1):
        
        # --- a. Update Disaster States (per region) ---
        for region in regional_hazard_states.keys():
            current_state = regional_hazard_states[region]
            regional_hazard_states[region] = get_next_disaster_state(current_state, region)
            
        # --- b. Process Arriving Resupplies ---
        # Loop backwards (from end to start) to safely remove items
        for i in range(len(pending_deliveries) - 1, -1, -1):
            order = pending_deliveries[i]
            order['days_left'] -= 1 # One day passes
            
            if order['days_left'] <= 0:
                # Delivery arrives! Find the DC to resupply
                dc_index = sim_dcs_df[sim_dcs_df['Node_ID'] == order['dc_id']].index
                
                if not dc_index.empty:
                    # Add to inventory, but don't exceed full capacity
                    current_inv = sim_dcs_df.loc[dc_index[0], 'inventory']
                    full_cap = sim_dcs_df.loc[dc_index[0], 'full_capacity']
                    
                    add_amount = min(order['amount'], full_cap - current_inv)
                    sim_dcs_df.loc[dc_index[0], 'inventory'] += add_amount
                    
                # Remove the order from the pending list
                pending_deliveries.pop(i)

        # --- c. Calculate Customer Demand ---
        total_demand_today = 0
        total_demand_met_today = 0
        
        # Create a list of all orders for the day
        daily_orders = []
        for _, customer in sim_customers_df.iterrows():
            # Generate random demand (avg +/- 30% std dev, never less than 0)
            avg_demand = customer['avg_daily_demand']
            demand = max(0, round(rng.normal(avg_demand, avg_demand * 0.3)))
            
            if demand > 0:
                daily_orders.append({
                    'customer_id': customer['Node_ID'],
                    'demand': demand
                })
                total_demand_today += demand

        # --- d. Fulfill Orders (Tactical Decision) ---
        for order in daily_orders:
            # Find the DC assigned to this customer by the *current policy*
            try:
                assigned_dc_id = policy_linkages_df.loc[
                    policy_linkages_df['To_Node'] == order['customer_id'], 
                    'From_Node'
                ].values[0]
            except IndexError:
                continue # This customer has no DC assigned in the policy

            # --- Failure Check 1: Is the assigned DC the one that's destroyed?
            if assigned_dc_id == disrupted_dc_id:
                continue # Order fails

            # Find the DC in our simulation's DC table
            dc_row = sim_dcs_df[sim_dcs_df['Node_ID'] == assigned_dc_id]
            
            if dc_row.empty:
                continue # This DC doesn't exist in our table
                
            dc_index = dc_row.index[0]
            current_inventory = sim_dcs_df.loc[dc_index, 'inventory']
            
            # --- Failure Check 2: Does the DC have enough inventory?
            if current_inventory >= order['demand']:
                # SUCCESS!
                sim_dcs_df.loc[dc_index, 'inventory'] -= order['demand']
                total_demand_met_today += order['demand']
            # else: Order fails (not enough stock)

        # --- e. Calculate & Store Service Level ---
        if total_demand_today > 0:
            service_level_today = total_demand_met_today / total_demand_today
        else:
            service_level_today = 1.0 # No demand = 100% service
        
        daily_service_level_history.append(service_level_today)
        total_demand_all += total_demand_today
        total_met_all += total_demand_met_today

        # --- f. DCs Place Resupply Orders ---
        for _, dc in sim_dcs_df.iterrows():
            # Skip the destroyed DC
            if dc['Node_ID'] == disrupted_dc_id:
                continue
                
            # Check if stock is below the threshold
            low_stock_level = dc['full_capacity'] * LOW_STOCK_THRESHOLD
            
            # Check if an order for this DC is *already* pending
            is_order_pending = any(p['dc_id'] == dc['Node_ID'] for p in pending_deliveries)
            
            if dc['inventory'] < low_stock_level and not is_order_pending:
                # Place a resupply order to fill back to 100%
                order_amount = dc['full_capacity'] - dc['inventory']
                
                # Find the DC's region and its current hazard state
                dc_region = dc['Region']
                hazard_state = regional_hazard_states.get(dc_region, 'Low')
                
                # Get the delay *based on* the hazard state
                delay_days = get_dc_resupply_delay(dc['Node_ID'], hazard_state)
                
                if delay_days < np.inf: # Check if resupply is even possible
                    pending_deliveries.append({
                        'dc_id': dc['Node_ID'],
                        'amount': order_amount,
                        'days_left': delay_days # Use the calculated, variable delay
                    })
    
    # --- 3. SIMULATION COMPLETE ---
    print(f"--- Simulation Complete for: {policy_name} ---")
    return {
        'daily_service': daily_service_level_history,
        'total_demand': total_demand_all,
        'total_met': total_met_all
    }

# --- End of Simulation Function ---


print("\n--- Phase 6 (New): Running and Assessing Resilience ---")

# --- 1. Run Simulation for Policy A ---
# We pass a 'deepcopy' of the DataFrames to ensure each
# simulation starts with the *exact same* fresh data.
results_policy_A = run_simulation(
    policy_A_df,
    copy.deepcopy(dcs_df),      
    copy.deepcopy(customers_df),
    warehouse_linkages_df,
    "Policy A (Don't Build)",
    DISRUPTED_DC
)

# --- 2. Run Simulation for Policy B ---
results_policy_B = run_simulation(
    policy_B_df,
    copy.deepcopy(dcs_df),
    copy.deepcopy(customers_df),
    warehouse_linkages_df,
    "Policy B (Use 'DC5')",
    DISRUPTED_DC
)

# --- 3. Plot the Resilience Curves ---
days = range(1, SIMULATION_DAYS + 1)
plt.figure(figsize=(12, 6))

plt.plot(days, results_policy_A['daily_service'], label="Policy A (Don't Build)", color='blue', alpha=0.8)
plt.plot(days, results_policy_B['daily_service'], label="Policy B (Use 'DC5')", color='red', alpha=0.8)

plt.title('Supply Chain Resilience Curve Comparison (DC4 Destroyed)', fontsize=16)
plt.xlabel('Time (Days)', fontsize=12)
plt.ylabel('Service Level (0.0 to 1.0)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.ylim(0, 1.05) # Set Y-axis from 0% to 105%
plt.tight_layout()

# Save the plot as an image file
plt.savefig('resilience_curve_comparison.png')
print("\nPlot saved as 'resilience_curve_comparison.png'")

# --- 4. Calculate "Vulnerability" (The Resilience Triangle Area) ---
# This is a single score for each policy. Lower is better.
vulnerability_A = sum(1.0 - sl for sl in results_policy_A['daily_service'])
vulnerability_B = sum(1.0 - sl for sl in results_policy_B['daily_service'])

print("\n--- Quantitative Results (Lower Score is Better) ---")

# --- 5. Statistical Evaluation ---
import numpy as _np

def bootstrap_ci(data, n_boot=2000, ci=0.95, seed=SEED):
    rng_local = _np.random.default_rng(seed)
    data = _np.array(data, dtype=float)
    means = _np.empty(n_boot, dtype=float)
    n = len(data)
    for i in range(n_boot):
        sample = rng_local.choice(data, size=n, replace=True)
        means[i] = sample.mean()
    lower = _np.quantile(means, (1-ci)/2)
    upper = _np.quantile(means, 1-(1-ci)/2)
    return lower, upper

daily_A = _np.array(results_policy_A['daily_service'], dtype=float)
daily_B = _np.array(results_policy_B['daily_service'], dtype=float)

# Accuracy as weighted service level across all days (total demand met / total demand)
accuracy_A = (results_policy_A['total_met'] / results_policy_A['total_demand']) if results_policy_A['total_demand'] > 0 else 1.0
accuracy_B = (results_policy_B['total_met'] / results_policy_B['total_demand']) if results_policy_B['total_demand'] > 0 else 1.0

mean_A, std_A = daily_A.mean(), daily_A.std(ddof=1)
mean_B, std_B = daily_B.mean(), daily_B.std(ddof=1)
ci_A = bootstrap_ci(daily_A, n_boot=2000, ci=0.95)
ci_B = bootstrap_ci(daily_B, n_boot=2000, ci=0.95)

# Paired t-test across days (A vs B)
t_stat, p_t = stats.ttest_rel(daily_B, daily_A, alternative='greater')  # Test if B > A
# Nonparametric Wilcoxon signed-rank test
try:
    w_stat, p_w = stats.wilcoxon(daily_B - daily_A, alternative='greater', zero_method='wilcox')
except Exception as e:
    w_stat, p_w = float('nan'), float('nan')

# Effect size (Cohen's d for paired data)
diff = daily_B - daily_A
cohens_d = diff.mean() / (diff.std(ddof=1) + 1e-12)

print("\\n--- Statistical Summary ---")
print("Policy A: Accuracy (weighted) = {accuracy_A:.4f}, Mean daily service = {mean_A:.4f} (SD = {std_A:.4f}), 95% CI (bootstrap) = [{ci_A[0]:.4f}, {ci_A[1]:.4f}]")
print("Policy B: Accuracy (weighted) = {accuracy_B:.4f}, Mean daily service = {mean_B:.4f} (SD = {std_B:.4f}), 95% CI (bootstrap) = [{ci_B[0]:.4f}, {ci_B[1]:.4f}]")
print("Paired t-test (B > A): t = {t_stat:.3f}, p = {p_t:.4g}")
print("Wilcoxon (B > A): W = {w_stat}, p = {p_w:.4g}")
print("Effect size (Cohen's d, paired) = {cohens_d:.3f}")

print(f"Policy A Vulnerability Score: {vulnerability_A:.2f}")
print(f"Policy B Vulnerability Score: {vulnerability_B:.2f}")

if vulnerability_B < vulnerability_A:
    print(">>> Policy B (Use 'DC5') is MORE RESILIENT.")
else:
    print(">>> Policy A (Don't Build) is MORE RESILIENT.")

print("\n--- Project Complete ---")

# Display the plot in a popup window *at the very end*
# The script will pause here until you close the plot window.
plt.show()