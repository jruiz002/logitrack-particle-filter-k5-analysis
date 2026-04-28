import numpy as np
from src.particle_filter import ParticleFilter, simular_vehiculo, alerta_colapso

np.random.seed(42)
real_path, observations = simular_vehiculo(30)
pf = ParticleFilter(5)
for t in range(30):
    pf.predict()
    pf.update(observations[t])
    pf.resample()
    
    colapso = alerta_colapso(pf.particles, 0.5)
    print(f"Paso {t}: real={real_path[t]}, est={pf.estimate()}, obs={observations[t]}, particulas={pf.particles}, std={np.std(pf.particles):.2f}, colapso={colapso}")
