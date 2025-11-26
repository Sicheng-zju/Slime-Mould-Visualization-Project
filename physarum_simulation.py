"""
Physarum Polycephalum Simulation (Slime Mould Model)
Based on the paper by Jeff Jones (2010):
"Characteristics of pattern formation and evolution in approximations of Physarum transport networks"
"""

import numpy as np
import time

# Try to import Cupy for GPU acceleration
try:
    import cupy as cp
    from cupyx.scipy.ndimage import convolve as convolve_gpu
    HAS_CUPY = True
except ImportError:
    import numpy as cp
    # Fallback for convolution if scipy is not available
    try:
        from scipy.ndimage import convolve as convolve_cpu
    except ImportError:
        convolve_cpu = None
    HAS_CUPY = False

class PhysarumSimulation:
    def __init__(
        self,
        width=512,
        height=512,
        pop_size=5000,
        sensor_angle=np.pi/4,  # 45 degrees
        turn_angle=np.pi/4,    # 45 degrees
        sensor_dist=9.0,
        step_size=1.0,
        decay_factor=0.9,
        use_gpu=False
    ):
        self.width = width
        self.height = height
        self.pop_size = pop_size
        self.sensor_angle = sensor_angle
        self.turn_angle = turn_angle
        self.sensor_dist = sensor_dist
        self.step_size = step_size
        self.decay_factor = decay_factor
        
        self.use_gpu = use_gpu and HAS_CUPY
        self.xp = cp if self.use_gpu else np
        
        # Initialize Agents
        # x, y, angle
        # Random positions in the center circle or full screen? Let's do full screen random.
        self.agents = self.xp.zeros((pop_size, 3), dtype=self.xp.float32)
        self.agents[:, 0] = self.xp.random.uniform(0, width, pop_size)
        self.agents[:, 1] = self.xp.random.uniform(0, height, pop_size)
        self.agents[:, 2] = self.xp.random.uniform(0, 2 * np.pi, pop_size)
        
        # Trail Map (Pheromone Grid)
        self.trail_map = self.xp.zeros((height, width), dtype=self.xp.float32)
        
        # Diffusion Kernel (3x3 Mean)
        self.diffuse_kernel = self.xp.ones((3, 3), dtype=self.xp.float32) / 9.0

    def step(self):
        """Execute one simulation step"""
        self._motor_stage()
        self._sensor_stage()
        self._deposit_stage()
        self._diffuse_decay_stage()
        
        return self.trail_map

    def _motor_stage(self):
        """Move agents forward"""
        xp = self.xp
        
        # Calculate new positions
        # x = x + step * cos(angle)
        # y = y + step * sin(angle)
        dx = self.step_size * xp.cos(self.agents[:, 2])
        dy = self.step_size * xp.sin(self.agents[:, 2])
        
        new_x = self.agents[:, 0] + dx
        new_y = self.agents[:, 1] + dy
        
        # Boundary handling: Bounce (Random Angle)
        # Check bounds
        mask_x_low = new_x < 0
        mask_x_high = new_x >= self.width
        mask_y_low = new_y < 0
        mask_y_high = new_y >= self.height
        
        mask_out = mask_x_low | mask_x_high | mask_y_low | mask_y_high
        
        # For agents out of bounds:
        # 1. Clamp position (so they don't crash)
        # 2. Assign new random angle
        
        # Update valid positions
        self.agents[~mask_out, 0] = new_x[~mask_out]
        self.agents[~mask_out, 1] = new_y[~mask_out]
        
        # Handle out of bounds agents
        if xp.any(mask_out):
            # Clamp to be safe
            self.agents[mask_out, 0] = xp.clip(new_x[mask_out], 0, self.width - 0.01)
            self.agents[mask_out, 1] = xp.clip(new_y[mask_out], 0, self.height - 0.01)
            
            # Random new angle
            self.agents[mask_out, 2] = xp.random.uniform(0, 2 * np.pi, int(xp.sum(mask_out)))

    def _sensor_stage(self):
        """Sense trails and turn"""
        xp = self.xp
        
        # Calculate sensor positions
        # Left, Front, Right
        angle_left = self.agents[:, 2] + self.sensor_angle
        angle_front = self.agents[:, 2]
        angle_right = self.agents[:, 2] - self.sensor_angle
        
        # Helper to get sensor coordinates
        def get_sensor_pos(angles):
            sx = self.agents[:, 0] + self.sensor_dist * xp.cos(angles)
            sy = self.agents[:, 1] + self.sensor_dist * xp.sin(angles)
            
            # Wrap or Clamp coordinates for sensing?
            # Usually periodic or clamp. Let's clamp.
            sx = xp.clip(sx, 0, self.width - 1).astype(xp.int32)
            sy = xp.clip(sy, 0, self.height - 1).astype(xp.int32)
            return sx, sy
        
        sl_x, sl_y = get_sensor_pos(angle_left)
        sf_x, sf_y = get_sensor_pos(angle_front)
        sr_x, sr_y = get_sensor_pos(angle_right)
        
        # Read trail values
        # trail_map[y, x]
        val_left = self.trail_map[sl_y, sl_x]
        val_front = self.trail_map[sf_y, sf_x]
        val_right = self.trail_map[sr_y, sr_x]
        
        # Steering Logic
        # F > L and F > R: Stay same (do nothing)
        # F < L and F < R: Rotate Randomly (Left or Right)
        # L > R: Rotate Left
        # R > L: Rotate Right
        
        # Random steer factor (small noise)
        # noise = xp.random.uniform(-0.1, 0.1, self.pop_size)
        
        # Masks
        mask_f_max = (val_front > val_left) & (val_front > val_right)
        mask_f_min = (val_front < val_left) & (val_front < val_right)
        mask_l_max = (val_left > val_right) & (~mask_f_max)
        mask_r_max = (val_right > val_left) & (~mask_f_max)
        
        # Apply turns
        # If F is min, turn random left or right? Or just turn angle?
        # Jones 2010: "rotate by RA" (Random Angle? No, Rotation Angle)
        
        # Turn Left
        self.agents[mask_l_max, 2] += self.turn_angle
        
        # Turn Right
        self.agents[mask_r_max, 2] -= self.turn_angle
        
        # Turn Randomly (if Front is weakest, confused)
        # Usually turn left or right randomly
        rand_turn = xp.where(xp.random.rand(int(xp.sum(mask_f_min))) > 0.5, self.turn_angle, -self.turn_angle)
        self.agents[mask_f_min, 2] += rand_turn

    def _deposit_stage(self):
        """Deposit pheromones"""
        xp = self.xp
        
        # Convert positions to integer indices
        ix = self.agents[:, 0].astype(xp.int32)
        iy = self.agents[:, 1].astype(xp.int32)
        
        # Clip just in case
        ix = xp.clip(ix, 0, self.width - 1)
        iy = xp.clip(iy, 0, self.height - 1)
        
        # Add value to trail map
        # We need to handle multiple agents on same pixel.
        # cupy.add.at or numpy.add.at
        if self.use_gpu:
            # Cupy scatter add
            # Flatten indices: idx = y * width + x
            flat_indices = iy * self.width + ix
            # Create a flat view or use atomic add
            # cp.add.at works in recent cupy versions?
            # Alternatively, use a histogram approach which is faster
            
            # Create a histogram of positions
            # bins = width * height
            # range = (0, width*height)
            counts, _ = cp.histogram(flat_indices, bins=self.width*self.height, range=(0, self.width*self.height))
            
            # Reshape and add
            self.trail_map += counts.reshape(self.height, self.width) * 5.0 # Deposit amount 5.0
            
            # Cap values to max?
            self.trail_map = cp.clip(self.trail_map, 0, 255)
            
        else:
            # Numpy
            np.add.at(self.trail_map, (iy, ix), 5.0)
            self.trail_map = np.clip(self.trail_map, 0, 255)

    def _diffuse_decay_stage(self):
        """Diffuse and Decay trails"""
        xp = self.xp
        
        # Diffuse (Convolution)
        if self.use_gpu:
            # Cupy convolution
            from cupyx.scipy.ndimage import convolve
            self.trail_map = convolve(self.trail_map, self.diffuse_kernel, mode='reflect')
        else:
            # Numpy/Scipy convolution
            if convolve_cpu:
                self.trail_map = convolve_cpu(self.trail_map, self.diffuse_kernel, mode='reflect')
            else:
                # Simple manual 3x3 mean filter if scipy is missing
                # This is slow but works without scipy
                padded = np.pad(self.trail_map, 1, mode='reflect')
                # Vectorized 3x3 mean
                self.trail_map = (
                    padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:] +
                    padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:] +
                    padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
                ) / 9.0
            
        # Decay
        self.trail_map *= self.decay_factor

    def get_trail_map_cpu(self):
        """Return trail map as numpy array (CPU)"""
        if self.use_gpu:
            # Use getattr to avoid static analysis errors
            if hasattr(self.trail_map, 'get'):
                return getattr(self.trail_map, 'get')()
            return self.trail_map
        return self.trail_map

if __name__ == '__main__':
    # Test
    sim = PhysarumSimulation(use_gpu=True)
    start = time.time()
    for i in range(100):
        sim.step()
    print(f"100 steps took {time.time() - start:.4f}s")
