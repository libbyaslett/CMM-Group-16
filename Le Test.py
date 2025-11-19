import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import splrep, splev
import math

# ============================================================================
# ISO 2631 FILTER (ORIGINAL POLYNOMIAL METHOD)
# ============================================================================

# ISO 2631 frequency weighting data
ISO_freq = np.array([0.5, 0.63, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.15, 4.0,
    5.0, 6.3, 8.0, 10.0, 12.5, 16.0, 20.0, 25.0, 31.5, 40.0,
    50.0, 63.0, 80.0])

ISO_weights = np.array([0.482, 0.484, 0.494, 0.531, 0.631, 0.804, 0.967,
    1.039, 1.054, 1.036, 0.988, 0.902, 0.768, 0.636,
    0.513, 0.405, 0.314, 0.246, 0.186, 0.132,
    0.100, 0.070, 0.045])

# Transform to logs and create polynomial fit (degree 5 as before)
log_f = np.log10(ISO_freq)
log_w = np.log10(ISO_weights)
coeffs = np.polyfit(log_f, log_w, 5)
p = np.poly1d(coeffs)

def ISO_filter(frequency):
    """
    Original ISO 2631 filter using polynomial fitting
    """
    # Handle any frequency values
    frequency = np.array(frequency)
    
    # For frequencies within ISO range, use polynomial
    valid_mask = (frequency >= 0.5) & (frequency <= 80)
    weights = np.ones_like(frequency) * 0.045  # Default to minimum weight
    
    # Apply polynomial only to valid frequencies
    if np.any(valid_mask):
        log_freq = np.log10(frequency[valid_mask])
        log_weight = p(log_freq)
        weights[valid_mask] = 10**log_weight
    
    return weights

def apply_iso_filter_simple(signal, time, dt):
    """
    Simple frequency-domain filtering using the original polynomial method
    """
    n = len(signal)
    fs = 1 / dt
    
    # Compute FFT
    frequencies = np.fft.rfftfreq(n, dt)
    fft_signal = np.fft.rfft(signal)
    
    # Get ISO weights using original polynomial method
    iso_weights = ISO_filter(frequencies)
    
    # Apply weights
    weighted_fft = fft_signal * iso_weights
    
    # Inverse FFT
    filtered_signal = np.fft.irfft(weighted_fft, n)
    
    return filtered_signal

# ============================================================================
# RMS/RMQ CALCULATOR WITH CREST FACTOR
# ============================================================================

def calculate_comfort_metrics(weighted_accel, time):
    """
    Calculate RMS or RMQ based on crest factor as per ISO 2631
    """
    # Calculate RMS (always needed for crest factor)
    rms_value = np.sqrt(np.mean(weighted_accel**2))
    
    # Calculate crest factor
    peak = np.max(np.abs(weighted_accel))
    crest_factor = peak / rms_value if rms_value > 0 else 0
    
    # Choose metric based on crest factor (ISO 2631 threshold = 9)
    if crest_factor > 9:
        # Rough road - use RMQ
        rmq_value = (np.mean(weighted_accel**4))**0.25
        return rmq_value, crest_factor, 'RMQ', rms_value
    else:
        # Smooth road - use RMS
        return rms_value, crest_factor, 'RMS', rms_value

# ============================================================================
# FLAT PENALTY FUNCTIONS FOR CONSTRAINTS
# ============================================================================

def calculate_suspension_deflection_penalty(y_rk, max_suspension_travel=0.15):
    """
    Calculate FLAT penalty for excessive suspension deflection (Δs = |x1 - x2|)
    
    Parameters:
    - y_rk: state vector [x1, x1_dot, x2, x2_dot]
    - max_suspension_travel: maximum allowable suspension travel (m), default 0.15m
    
    Returns:
    - penalty: suspension deflection penalty (FLAT penalty)
    - max_deflection: maximum suspension deflection observed
    """
    x1 = y_rk[0, :]  # Car body position
    x2 = y_rk[2, :]  # Wheel position
    
    # Calculate suspension deflection
    suspension_deflection = np.abs(x1 - x2)
    max_deflection = np.max(suspension_deflection)
    
    # Apply FLAT penalty if exceeds tolerance (similar to image)
    if max_deflection > max_suspension_travel:
        penalty = 1  # FLAT penalty value
    else:
        penalty = 0.0
    
    return penalty, max_deflection

def calculate_tire_force_penalty(y_rk, kt, road_spline, vehicle_speed, time, min_force_variance=1000):
    """
    Calculate FLAT penalty for insufficient tire contact force variance (Ft = kt * (x2 - xr))
    
    Parameters:
    - y_rk: state vector [x1, x1_dot, x2, x2_dot]
    - kt: tire stiffness (N/m)
    - road_spline: spline representation of road profile
    - vehicle_speed: vehicle speed (m/s)
    - time: time vector
    - min_force_variance: minimum allowable variance in tire force (N²), default 1000
    
    Returns:
    - penalty: tire force variance penalty (FLAT penalty)
    - force_variance: variance of tire contact force
    """
    x2 = y_rk[2, :]  # Wheel position
    
    # Get road profile at each time step
    positions = vehicle_speed * time
    xr = np.array([get_road_height(road_spline, pos) for pos in positions])
    
    # Calculate tire contact force
    tire_force = kt * (x2 - xr)
    
    # Calculate variance
    force_variance = np.var(tire_force)
    
    # Apply FLAT penalty if below minimum tolerance (similar to image)
    if force_variance < min_force_variance:
        penalty = 0.01  # FLAT penalty value
    else:
        penalty = 0.0
    
    return penalty, force_variance

def apply_frequency_weighting_complete(acceleration, time, y_rk, kt, road_spline, vehicle_speed):
    """
    Complete frequency weighting pipeline with RMS/RMQ calculation and FLAT penalties
    """
    # Apply ISO 2631 frequency weighting
    weighted_accel = apply_iso_filter_simple(acceleration, time, time[1]-time[0])
    
    # Calculate comfort metrics
    comfort_value, crest_factor, metric_used, rms_value = calculate_comfort_metrics(weighted_accel, time)
    
    # Calculate FLAT penalties
    suspension_penalty, max_deflection = calculate_suspension_deflection_penalty(y_rk)
    tire_penalty, force_variance = calculate_tire_force_penalty(y_rk, kt, road_spline, vehicle_speed, time)
    
    # ADD PENALTIES DIRECTLY TO COMFORT VALUE
    comfort_with_penalties = comfort_value + suspension_penalty + tire_penalty
    
    return (weighted_accel, comfort_with_penalties, crest_factor, metric_used, rms_value,
            suspension_penalty, tire_penalty, max_deflection, force_variance)

# ============================================================================
# SYSTEM PARAMETERS
# ============================================================================

VEHICLE_CONFIGS = {
    'Tesla_Model_X': {
        'M1': 625, 'M2': 50, 'k': 35000, 'kt': 250000, 
        'c_range': (500, 5000), 'c_initial': 2500
    },
    'BMW_i4': {
        'M1': 550, 'M2': 45, 'k': 30000, 'kt': 230000,
        'c_range': (400, 4500), 'c_initial': 2250
    },
    'Nissan_Leaf': {
        'M1': 500, 'M2': 40, 'k': 25000, 'kt': 200000,
        'c_range': (300, 4000), 'c_initial': 2000
    }
}

VEHICLE_SPEED = 10
SIM_TIME = 8
DT = 0.01

# ============================================================================
# HIGH CREST FACTOR ROAD PROFILE
# ============================================================================

road_length = 100
No_points_smooth = 20 
No_points_rough = 2000  # EXTREME density for maximum sharpness
h_range_smooth = 0.02
h_range_rough = 0.5     # ABSOLUTELY flat base
No_profiles = 1

smooth_roads = {}
rough_roads = {}
 
def smooth_road_gen(seed, No_points_smooth, road_length, h_range_smooth):
    np.random.seed(seed)
    x_pos_smooth = np.linspace(0, road_length, No_points_smooth)
    h_values_smooth = np.random.uniform(-h_range_smooth, h_range_smooth, No_points_smooth)
    h_values_smooth[0] = 0
    h_values_smooth[-1] = 0
    return splrep(x_pos_smooth, h_values_smooth)


def rough_road_gen(seed, No_points_rough, road_length, h_range_rough):
    """
    *** REALISTIC HIGH CREST FACTOR STRATEGY ***
    Create natural rough road base + sharp impulses for CF > 9
    """
    np.random.seed(seed)
    
    x_pos_rough = np.linspace(0, road_length, No_points_rough)
    
    # LAYER 1: Natural rough road base (moderate amplitude, high frequency)
    # Use many points for continuous undulations
    base_amplitude = 0.05  # 5cm typical rough road variation
    h_values_rough = np.random.uniform(-base_amplitude, base_amplitude, No_points_rough)
    
    # Smooth the base slightly to avoid excessive high-frequency noise
    # Apply a simple moving average
    window = 5
    h_values_rough = np.convolve(h_values_rough, np.ones(window)/window, mode='same')
    
    # LAYER 2: Add medium-scale features (realistic road deterioration)
    n_medium_features = np.random.randint(5, 8)
    for _ in range(n_medium_features):
        pos = np.random.uniform(10, road_length - 10)
        idx = np.argmin(np.abs(x_pos_rough - pos))
        width = np.random.randint(20, 40)  # Feature width in samples
        
        # Create a bump or dip with gradual slopes
        for j in range(-width, width):
            if 0 <= idx + j < No_points_rough:
                # Gaussian-like shape
                amplitude = np.random.uniform(0.045, 0.065)
                sign = np.random.choice([-1, 1])
                h_values_rough[idx + j] += sign * amplitude * np.exp(-(j**2)/(2*(width/3)**2))
    
    # LAYER 3: Add SHARP IMPULSES for high crest factor (CF > 9)
    # These are the key to achieving CF > 9 while keeping realistic base
    n_impulses = np.random.randint(3, 5)  # 3-4 sharp impulses
    impulse_positions = np.linspace(20, road_length - 20, n_impulses)
    
    for pos in impulse_positions:
        idx = np.argmin(np.abs(x_pos_rough - pos))
        
        # Sharp spike/pothole: very high amplitude, very narrow width
        impulse_amplitude = np.random.uniform(0.3, 0.6)  # 40-70cm impulse
        impulse_sign = np.random.choice([-1, 1])
        impulse_width = 5 # Very narrow = sharp acceleration
        
        # Apply sharp impulse
        for j in range(-impulse_width, impulse_width + 1):
            if 0 <= idx + j < No_points_rough:
                # Triangular sharp peak
                decay = 1.0 - abs(j) / (impulse_width + 1)
                h_values_rough[idx + j] += impulse_sign * impulse_amplitude * decay
    
    # Ensure start and end are exactly zero
    h_values_rough[0] = 0
    h_values_rough[-1] = 0
    
    return splrep(x_pos_rough, h_values_rough)

def get_road_height(road_spline, position):
    """
    Get road height at given position
    """
    return splev(position, road_spline)

# Generate road profiles
for i in range(No_profiles):
    smooth_roads[i] = smooth_road_gen(1 + i, No_points_smooth, road_length, h_range_smooth)
    rough_roads[i] = rough_road_gen(4 + i, No_points_rough, road_length, h_range_rough)

# ============================================================================
# ODE SOLVERS
# ============================================================================

def solve_suspension_odes_rk4(c, M1, M2, k, kt, road_spline, vehicle_speed, sim_time, h=0.001):
    """
    Solve quarter-car suspension ODEs using RK4 method
    """
    def model(y, t):
        x1, x1_dot, x2, x2_dot = y
        position = vehicle_speed * t
        xr = get_road_height(road_spline, position)
        x1_ddot = -(k * (x1 - x2) + c * (x1_dot - x2_dot)) / M1
        x2_ddot = (k * (x1 - x2) + c * (x1_dot - x2_dot) - kt * (x2 - xr)) / M2
        return [x1_dot, x1_ddot, x2_dot, x2_ddot]

    n_step = math.ceil(sim_time/h)
    y_rk = np.zeros((4, n_step+1))
    t_rk = np.zeros(n_step+1)
    y_rk[:, 0] = [0, 0, 0, 0]
    t_rk[0] = 0
    
    for i in range(n_step):
        t_rk[i+1] = t_rk[i] + h
    
    for i in range(n_step):
        y_current = y_rk[:, i]
        t_current = t_rk[i]
        k1 = model(y_current, t_current)
        k2 = model(y_current + np.array(k1) * h/2, t_current + h/2)
        k3 = model(y_current + np.array(k2) * h/2, t_current + h/2)
        k4 = model(y_current + np.array(k3) * h, t_current + h)
        slope = (np.array(k1) + 2*np.array(k2) + 2*np.array(k3) + np.array(k4)) / 6
        y_rk[:, i+1] = y_current + h * slope
    
    return t_rk, y_rk

# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_enhanced_three_graph_layout(vehicle_name, road_type, road_index, t_rk, y_rk, road_spline, kt, vehicle_speed):
    """
    Create 3-panel figure with road profile, acceleration, and weighted acceleration
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
    
    # Extract acceleration data
    accel_rk = y_rk[1, :]
    dt = t_rk[1] - t_rk[0]
    
    print(f"\n=== {vehicle_name} - {road_type} Road {road_index+1} ===")
    
    # Apply complete frequency weighting with RMS/RMQ calculation and FLAT penalties
    (weighted_accel, comfort_with_penalties, crest_factor, metric_used, rms_value,
     suspension_penalty, tire_penalty, max_deflection, force_variance) = apply_frequency_weighting_complete(
        accel_rk, t_rk, y_rk, kt, road_spline, vehicle_speed)
    
    # Calculate original comfort value (without penalties)
    original_comfort_value, _, _, _ = calculate_comfort_metrics(weighted_accel, t_rk)
    
    # Calculate additional statistics
    raw_rms = np.sqrt(np.mean(accel_rk**2))
    filtered_rms = np.sqrt(np.mean(weighted_accel**2))
    raw_max = np.max(np.abs(accel_rk))
    filtered_max = np.max(np.abs(weighted_accel))
    
    print(f"Raw:     Max = {raw_max:.6f} m/s², RMS = {raw_rms:.6f} m/s²")
    print(f"Filtered: Max = {filtered_max:.6f} m/s², RMS = {filtered_rms:.6f} m/s²")
    print(f"Crest Factor: {crest_factor:.3f}")
    print(f"Original Comfort Metric ({metric_used}): {original_comfort_value:.6f} m/s²")
    print(f"Suspension Deflection: Max = {max_deflection:.6f} m, Penalty = {suspension_penalty:.2f}")
    print(f"Tire Force Variance: {force_variance:.2f} N², Penalty = {tire_penalty:.2f}")
    print(f"Comfort Value WITH Penalties: {comfort_with_penalties:.6f} m/s²")
    
    # 1. ROAD PROFILE
    road_positions = np.linspace(0, road_length, 1000)
    road_heights = [get_road_height(road_spline, pos) for pos in road_positions]
    ax1.plot(road_positions, road_heights, 'g-', linewidth=1.5, alpha=0.8)
    ax1.set_ylabel('Road Height (m)', fontsize=12)
    ax1.set_title(f'{vehicle_name} - Road Profile (Road: {road_type} {road_index+1})', 
                  fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, road_length])
    
    # 2. RAW SPRUNG MASS ACCELERATION
    ax2.plot(t_rk, accel_rk, 'b-', linewidth=1.2, alpha=0.8)
    ax2.set_ylabel('Raw Acceleration (m/s²)', fontsize=12)
    ax2.set_title(f'Raw Sprung Mass Acceleration', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, SIM_TIME])
    
    # 3. ISO 2631 WEIGHTED ACCELERATION
    ax3.plot(t_rk, weighted_accel, 'r-', linewidth=1.2, alpha=0.8)
    ax3.set_xlabel('Time (s)', fontsize=12)
    ax3.set_ylabel('Weighted Acceleration (m/s²)', fontsize=12)
    ax3.set_title(f'ISO 2631 Frequency-Weighted Acceleration (Crest Factor: {crest_factor:.2f})', 
                  fontsize=11, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim([0, SIM_TIME])
    
    # Add enhanced statistics text with penalties
    textstr = (f'Raw RMS: {raw_rms:.4f} m/s²\n'
               f'Filtered RMS: {filtered_rms:.4f} m/s²\n'
               f'Crest Factor: {crest_factor:.3f}\n'
               f'Original Comfort ({metric_used}): {original_comfort_value:.4f} m/s²\n'
               f'Susp Penalty: {suspension_penalty:.2f}\n'
               f'Tire Penalty: {tire_penalty:.2f}\n'
               f'FINAL Comfort: {comfort_with_penalties:.4f} m/s²')
    props = dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
    ax3.text(0.02, 0.98, textstr, transform=ax3.transAxes, fontsize=9,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    return (fig, weighted_accel, comfort_with_penalties, crest_factor, metric_used,
            suspension_penalty, tire_penalty, max_deflection, force_variance, original_comfort_value)

# ============================================================================
# COMPREHENSIVE SUMMARY TABLE FUNCTION
# ============================================================================

def print_comprehensive_summary(summary_data):
    """
    Print a comprehensive summary table of all results
    """
    print("\n" + "=" * 150)
    print("COMPREHENSIVE SUMMARY TABLE - ALL 18 SIMULATIONS")
    print("=" * 150)
    print(f"{'#':<3} {'Vehicle':<15} {'Road Type':<10} {'Road':<5} {'Max Accel':<12} {'RMS Accel':<12} {'Crest Fact':<12} {'Metric':<6} {'Comfort Val':<12} {'Status':<10}")
    print("-" * 150)
    
    for i, data in enumerate(summary_data, 1):
        status = "RMQ ACTIVE" if data['Crest Factor'] > 9 else "RMS ONLY"
        print(f"{i:<3} {data['Vehicle']:<15} {data['Road Type']:<10} {data['Road Index']:<5} "
              f"{data['Max |Accel|']:<12.6f} {data['RMS Accel']:<12.6f} {data['Crest Factor']:<12.3f} "
              f"{data['Metric']:<6} {data['Comfort Value']:<12.6f} {status:<10}")
    
    print("-" * 150)
    
    # Calculate statistics
    rough_roads = [d for d in summary_data if d['Road Type'] == 'Rough']
    smooth_roads = [d for d in summary_data if d['Road Type'] == 'Smooth']
    
    rough_with_rmq = sum(1 for d in rough_roads if d['Metric'] == 'RMQ')
    rough_avg_cf = np.mean([d['Crest Factor'] for d in rough_roads])
    smooth_avg_cf = np.mean([d['Crest Factor'] for d in smooth_roads])
    
    rough_avg_comfort = np.mean([d['Comfort Value'] for d in rough_roads])
    smooth_avg_comfort = np.mean([d['Comfort Value'] for d in smooth_roads])
    
    # Penalty statistics
    rough_with_susp_penalty = sum(1 for d in rough_roads if d['Suspension Penalty'] > 0)
    rough_with_tire_penalty = sum(1 for d in rough_roads if d['Tire Penalty'] > 0)
    smooth_with_susp_penalty = sum(1 for d in smooth_roads if d['Suspension Penalty'] > 0)
    smooth_with_tire_penalty = sum(1 for d in smooth_roads if d['Tire Penalty'] > 0)
    
    print(f"\nSUMMARY STATISTICS:")
    print(f"  Rough Roads: {len(rough_roads)} total, {rough_with_rmq} using RMQ ({rough_with_rmq/len(rough_roads)*100:.1f}%)")
    print(f"  Smooth Roads: {len(smooth_roads)} total, all using RMS")
    print(f"  Average Crest Factor - Rough: {rough_avg_cf:.2f}, Smooth: {smooth_avg_cf:.2f}")
    print(f"  Average Comfort Value - Rough: {rough_avg_comfort:.6f} m/s², Smooth: {smooth_avg_comfort:.6f} m/s²")
    
    print(f"\nPENALTY STATISTICS:")
    print(f"  Rough Roads with Suspension Penalty: {rough_with_susp_penalty}/{len(rough_roads)}")
    print(f"  Rough Roads with Tire Force Penalty: {rough_with_tire_penalty}/{len(rough_roads)}")
    print(f"  Smooth Roads with Suspension Penalty: {smooth_with_susp_penalty}/{len(smooth_roads)}")
    print(f"  Smooth Roads with Tire Force Penalty: {smooth_with_tire_penalty}/{len(smooth_roads)}")
    
    # Vehicle-specific statistics
    print(f"\nVEHICLE PERFORMANCE SUMMARY:")
    vehicles = list(VEHICLE_CONFIGS.keys())
    for vehicle in vehicles:
        vehicle_rough = [d for d in rough_roads if d['Vehicle'] == vehicle]
        if vehicle_rough:
            avg_cf = np.mean([d['Crest Factor'] for d in vehicle_rough])
            avg_comfort = np.mean([d['Comfort Value'] for d in vehicle_rough])
            rmq_count = sum(1 for d in vehicle_rough if d['Metric'] == 'RMQ')
            print(f"  {vehicle:<15}: Avg CF = {avg_cf:.2f}, Avg Comfort = {avg_comfort:.6f} m/s², RMQ roads = {rmq_count}/{len(vehicle_rough)}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_enhanced_complete_analysis():
    """
    Run complete suspension analysis with enhanced three-panel plotting
    """
    results = {}
    h = 0.001
    
    vehicle_names = list(VEHICLE_CONFIGS.keys())
    summary_data = []
    
    print("HIGH CREST FACTOR ANALYSIS - COMPREHENSIVE RESULTS")
    print("=" * 100)
    print(f"{'Vehicle':<15} {'Road Type':<10} {'Road':<5} {'Max Accel':<12} {'RMS Accel':<12} {'Crest Fact':<12} {'Metric':<6} {'Comfort+Pen':<12}")
    print("-" * 100)
    
    for vehicle_name in vehicle_names:
        config = VEHICLE_CONFIGS[vehicle_name]
        c, M1, M2, k, kt = config['c_initial'], config['M1'], config['M2'], config['k'], config['kt']
        
        # Test smooth roads (3 profiles)
        for road_idx in range(No_profiles):
            t_rk, y_rk = solve_suspension_odes_rk4(c, M1, M2, k, kt, smooth_roads[road_idx], VEHICLE_SPEED, SIM_TIME, h)
            
            (fig, weighted_accel, comfort_with_penalties, crest_factor, metric_used,
             suspension_penalty, tire_penalty, max_deflection, force_variance, original_comfort) = plot_enhanced_three_graph_layout(
                vehicle_name, 'smooth', road_idx, t_rk, y_rk, smooth_roads[road_idx], kt, VEHICLE_SPEED
            )
            
            # Calculate metrics
            max_accel = np.max(np.abs(y_rk[1, :]))
            rms_accel = np.sqrt(np.mean(y_rk[1, :]**2))
            
            summary_data.append({
                'Vehicle': vehicle_name, 'Road Type': 'Smooth', 'Road Index': road_idx + 1,
                'Max |Accel|': max_accel, 'RMS Accel': rms_accel,
                'Crest Factor': crest_factor, 'Metric': metric_used, 'Comfort Value': comfort_with_penalties,
                'Suspension Penalty': suspension_penalty, 'Tire Penalty': tire_penalty,
                'Max Deflection': max_deflection, 'Force Variance': force_variance,
                'Original Comfort': original_comfort
            })
            
            print(f"{vehicle_name:<15} {'Smooth':<10} {road_idx+1:<5} {max_accel:<12.6f} {rms_accel:<12.6f} {crest_factor:<12.3f} {metric_used:<6} {comfort_with_penalties:<12.6f}")
            plt.show()
        
        # Test rough roads (3 profiles)
        for road_idx in range(No_profiles):
            t_rk, y_rk = solve_suspension_odes_rk4(c, M1, M2, k, kt, rough_roads[road_idx], VEHICLE_SPEED, SIM_TIME, h)
            
            (fig, weighted_accel, comfort_with_penalties, crest_factor, metric_used,
             suspension_penalty, tire_penalty, max_deflection, force_variance, original_comfort) = plot_enhanced_three_graph_layout(
                vehicle_name, 'rough', road_idx, t_rk, y_rk, rough_roads[road_idx], kt, VEHICLE_SPEED
            )
            
            # Calculate metrics
            max_accel = np.max(np.abs(y_rk[1, :]))
            rms_accel = np.sqrt(np.mean(y_rk[1, :]**2))
            
            summary_data.append({
                'Vehicle': vehicle_name, 'Road Type': 'Rough', 'Road Index': road_idx + 1,
                'Max |Accel|': max_accel, 'RMS Accel': rms_accel,
                'Crest Factor': crest_factor, 'Metric': metric_used, 'Comfort Value': comfort_with_penalties,
                'Suspension Penalty': suspension_penalty, 'Tire Penalty': tire_penalty,
                'Max Deflection': max_deflection, 'Force Variance': force_variance,
                'Original Comfort': original_comfort
            })
            
            print(f"{vehicle_name:<15} {'Rough':<10} {road_idx+1:<5} {max_accel:<12.6f} {rms_accel:<12.6f} {crest_factor:<12.3f} {metric_used:<6} {comfort_with_penalties:<12.6f}")
            plt.show()
    
    return results, summary_data

if __name__ == "__main__":
    print("HIGH CREST FACTOR SUSPENSION ANALYSIS")
    print("=" * 80)
    print("STRATEGY: Minimal features + Maximum peaks for Crest Factor > 9")
    print(f"Generating {No_profiles} profiles each for {len(VEHICLE_CONFIGS)} vehicles")
    print("=" * 80)
    
    all_results, summary_data = run_enhanced_complete_analysis()
    
    # Print comprehensive summary table
    print_comprehensive_summary(summary_data)
    
    # Final summary
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE - KEY RESULTS")
    print("=" * 80)
    
    # Count RMS vs RMQ usage and check crest factors
    rough_road_data = [d for d in summary_data if d['Road Type'] == 'Rough']
    rmq_count = sum(1 for d in rough_road_data if d['Metric'] == 'RMQ')
    high_cf_count = sum(1 for d in rough_road_data if d['Crest Factor'] > 9)
    
    print(f"Total simulations: {len(summary_data)}")
    print(f"Rough roads analyzed: {len(rough_road_data)}")
    print(f"Rough roads with Crest Factor > 9: {high_cf_count}/{len(rough_road_data)}")
    print(f"Rough roads using RMQ: {rmq_count}/{len(rough_road_data)}")
    
    # Show crest factor statistics
    rough_cf_values = [d['Crest Factor'] for d in rough_road_data]
    if rough_cf_values:
        print(f"Crest Factor range on rough roads: {min(rough_cf_values):.2f} - {max(rough_cf_values):.2f}")
        print(f"Average Crest Factor on rough roads: {np.mean(rough_cf_values):.2f}")
        
        # Success rate
        above_9 = sum(1 for cf in rough_cf_values if cf > 9)
        success_rate = above_9 / len(rough_cf_values) * 100
        print(f"SUCCESS RATE: {above_9}/{len(rough_cf_values)} rough roads have CF > 9 ({success_rate:.1f}%)")
        
        if success_rate >= 80:
            print("🎉 EXCELLENT - RMQ is being properly triggered for rough roads!")
        elif success_rate >= 50:
            print("✅ GOOD - Most rough roads are using RMQ")
        else:
            print("⚠️ NEEDS IMPROVEMENT - Less than half of rough roads use RMQ")
    
    print("=" * 80)