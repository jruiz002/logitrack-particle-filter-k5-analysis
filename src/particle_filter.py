import numpy as np
import matplotlib.pyplot as plt

NUM_LANES = 20

def simular_vehiculo(pasos):
    """
    Genera una trayectoria real oculta y las observaciones del sensor correspondientes.
    Dominio: 20 carriles (0-19)
    Dinámica: ±1 o 0 con prob uniforme. Reflexión en los bordes.
    Sensor: P(sensor=h) = 0.6, P(sensor=h±1) = 0.2 cada uno.
    """
    np.random.seed()  # Ensure randomness
    real_path = []
    observations = []
    
    current_lane = np.random.randint(0, NUM_LANES)
    
    for _ in range(pasos):
        # Dinámica de movimiento (±1 o 0, prob uniforme)
        move = np.random.choice([-1, 0, 1])
        current_lane += move
        
        # Reflexión en los bordes
        if current_lane < 0:
            current_lane = 1
        if current_lane >= NUM_LANES:
            current_lane = NUM_LANES - 2
            
        real_path.append(current_lane)
        
        # Modelo de sensor
        # Probabilidades base
        probs = np.ones(NUM_LANES) * (0.0001) # Resto distribuido uniformemente (muy pequeño para no alterar el 1.0)
        probs[current_lane] = 0.6
        if current_lane > 0:
            probs[current_lane - 1] = 0.2
        if current_lane < NUM_LANES - 1:
            probs[current_lane + 1] = 0.2
            
        # Normalizar para asegurar que sumen 1
        probs /= np.sum(probs)
        
        obs = np.random.choice(np.arange(NUM_LANES), p=probs)
        observations.append(obs)
        
    return real_path, observations

class ParticleFilter:
    def __init__(self, K):
        self.K = K
        self.particles = np.random.randint(0, NUM_LANES, size=K)
        self.weights = np.ones(K) / K
        
    def predict(self):
        # Dinámica de movimiento
        moves = np.random.choice([-1, 0, 1], size=self.K)
        self.particles += moves
        
        # Reflexión en los bordes
        self.particles = np.where(self.particles < 0, 1, self.particles)
        self.particles = np.where(self.particles >= NUM_LANES, NUM_LANES - 2, self.particles)
        
    def update(self, obs):
        for i, p in enumerate(self.particles):
            if p == obs:
                prob = 0.6
            elif abs(p - obs) == 1:
                prob = 0.2
            else:
                prob = 0.0001 # Resto distribuido uniformemente
            self.weights[i] *= prob
            
        weight_sum = np.sum(self.weights)
        if weight_sum == 0:
            # Si todas las partículas tienen probabilidad 0 (colapso irrecuperable), re-inicializar
            self.weights = np.ones(self.K) / self.K
        else:
            self.weights /= weight_sum
            
    def resample(self):
        # Muestreo sistemático o ruleta
        indices = np.random.choice(np.arange(self.K), size=self.K, p=self.weights)
        self.particles = self.particles[indices]
        self.weights = np.ones(self.K) / self.K
        
    def estimate(self):
        return np.mean(self.particles)

def alerta_colapso(particulas, umbral):
    """
    Heurística para detectar colapso de partículas.
    Métrica de diversidad: Desviación estándar de las posiciones de las partículas.
    Si la desviación estándar es menor al umbral, se considera que hay colapso.
    """
    diversidad = np.std(particulas)
    return diversidad < umbral

def visualizar_paso(real_pos, estimacion, particulas, paso, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 2))
    
    ax.set_xlim(-1, NUM_LANES)
    ax.set_ylim(-1, 2)
    ax.set_yticks([])
    ax.set_xticks(range(NUM_LANES))
    
    # Dibujar partículas
    y_particles = np.random.uniform(0.1, 0.9, size=len(particulas)) # Jitter visual
    ax.scatter(particulas, y_particles, c='blue', alpha=0.5, label='Partículas')
    
    # Dibujar posición real
    ax.axvline(x=real_pos, color='green', linestyle='-', label='Posición Real')
    
    # Dibujar estimación
    ax.axvline(x=estimacion, color='red', linestyle='--', label='Estimación')
    
    ax.set_title(f"Paso {paso}")
    if paso == 0:
        ax.legend()
