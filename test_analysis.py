import numpy as np
from src.particle_filter import ParticleFilter, simular_vehiculo
from src.experiments import run_experiment

escenarios, _, _ = run_experiment(5)
esc_sorted = sorted(escenarios, key=lambda x: x['error_promedio'], reverse=True)
top_5 = esc_sorted[:5]

for i, esc in enumerate(top_5):
    print(f"\nScenario {i+1} (ID: {esc['id']}, Avg Error: {esc['error_promedio']:.2f})")
    print(f"Real Path: {esc['real_path']}")
    print(f"Observations: {esc['observations']}")
    # Print the distance between observation and real path at each step
    obs_error = [abs(esc['real_path'][t] - esc['observations'][t]) for t in range(30)]
    print(f"Observation error from real path: {obs_error}")
    # See if there were sequence of bad observations or if the filter collapsed far away
    # Check if particles collapsed:
    collapsed_steps = 0
    for t in range(30):
        if np.std(esc['particulas'][t]) < 0.5:
            collapsed_steps += 1
    print(f"Collapsed steps: {collapsed_steps}/30")
