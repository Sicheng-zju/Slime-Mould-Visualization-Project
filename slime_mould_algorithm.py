"""
黏菌算法 (Slime Mould Algorithm, SMA)
一种基于黏菌觅食行为的群智能优化算法
"""

import numpy as np
from typing import Callable, Tuple, List, Dict

# 尝试导入 Cupy 以支持 GPU 加速
try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    import numpy as cp  # 如果没有 Cupy，回退到 Numpy


class SlimeMouldAlgorithm:
    """黏菌算法实现类"""
    
    def __init__(
        self,
        fitness_func: Callable,
        dim: int,
        pop_size: int = 30,
        max_iter: int = 100,
        lb: float = -100,
        ub: float = 100,
        use_gpu: bool = False
    ):
        """
        初始化黏菌算法
        
        参数:
            fitness_func: 适应度函数
            dim: 问题维度
            pop_size: 种群大小
            max_iter: 最大迭代次数
            lb: 搜索空间下界
            ub: 搜索空间上界
            use_gpu: 是否使用 GPU 加速
        """
        self.use_gpu = use_gpu and HAS_CUPY
        self.xp = cp if self.use_gpu else np
        
        self.fitness_func = fitness_func
        self.dim = dim
        self.pop_size = pop_size
        self.max_iter = max_iter
        
        # 确保 lb 和 ub 是数组
        if isinstance(lb, (int, float)):
            self.lb = self.xp.ones(dim) * lb
        else:
            self.lb = self.xp.array(lb) if self.use_gpu else np.array(lb)
            
        if isinstance(ub, (int, float)):
            self.ub = self.xp.ones(dim) * ub
        else:
            self.ub = self.xp.array(ub) if self.use_gpu else np.array(ub)
        
        # 初始化种群
        self.population = self.xp.random.uniform(self.lb, self.ub, (self.pop_size, self.dim))  # type: ignore
        
        # 存储历史信息
        self.history = {
            'best_fitness': [],
            'avg_fitness': [],
            'best_position': [],
            'population': []
        }
        
        # 最优解
        self.best_position = None
        self.best_fitness = float('inf')
        
    def optimize(self):
        """
        执行优化过程
        
        返回:
            best_position: 最优位置
            best_fitness: 最优适应度值
            history: 优化历史记录
        """
        xp = self.xp
        
        # 计算初始适应度 (向量化)
        # 适应度函数需要支持批量计算
        fitness = self.fitness_func(self.population, xp)
        
        # 排序并找到最优解
        sorted_indices = xp.argsort(fitness)
        self.best_position = self.population[sorted_indices[0]].copy()
        self.best_fitness = fitness[sorted_indices[0]]
        
        # 迭代优化
        for iteration in range(self.max_iter):
            # 计算权重 (VC)
            vc = 1 - iteration / self.max_iter
            
            # 计算 a 参数
            a_input = -(iteration / self.max_iter) + 1
            # 转换为数组以兼容 Cupy 的 clip 方法 (避免 'float' object has no attribute 'clip')
            a_input = xp.array(a_input)
            a_input = xp.clip(a_input, -0.9999, 0.9999)
            a = xp.arctanh(a_input)
            
            # 计算 b 参数
            b = 1 - iteration / self.max_iter
            
            # 计算每个黏菌的权重
            sorted_fitness = fitness[sorted_indices]
            
            # 避免除零错误
            fitness_range = xp.max(sorted_fitness) - xp.min(sorted_fitness)
            
            # 向量化计算权重 s
            s = xp.zeros(self.pop_size)
            half_pop = self.pop_size // 2
            
            # 前半部分
            indices_first_half = sorted_indices[:half_pop]
            # 排名从 1 到 half_pop
            ranks = xp.arange(1, half_pop + 1)
            
            if fitness_range < 1e-10:
                s[indices_first_half] = 1.0
            else:
                # log((best - worst) / (fitness - worst) + 1) ? No, original code logic:
                # 1 - (i + 1) / (self.pop_size // 2) ? No, original code:
                # s[sorted_indices[i]] = 1 - (i + 1) / (self.pop_size // 2)
                # Wait, original code logic:
                # if i < self.pop_size // 2: s[sorted_indices[i]] = 1 - (i + 1) / (self.pop_size // 2)
                # else: s[sorted_indices[i]] = 0
                # But wait, original code logic for s calculation was:
                # if np.max(sorted_fitness) - np.min(sorted_fitness) < 1e-10: s = np.ones...
                # else: ...
                
                # Let's replicate original logic vectorized
                s[indices_first_half] = 1 - ranks / half_pop
            
            # 后半部分默认为 0 (s initialized to zeros)
            
            # 归一化权重? Original code: s = s / (np.sum(s) + 1e-10) ? No, original code didn't normalize s?
            # Wait, let me check original code.
            # Original: s = np.zeros... loop... then:
            # s = s / (np.sum(s) + 1e-10) ? No, I don't see normalization in my previous read_file output?
            # Let me check the read_file output again.
            # "s = s / (np.sum(s) + 1e-10)" IS in the original code I read!
            # Line 148 in original file.
            # Okay, I will keep it.
            
            # But wait, the original code logic for s calculation inside the loop:
            # if i < self.pop_size // 2: s[sorted_indices[i]] = 1 - (i + 1) / (self.pop_size // 2)
            # else: s[sorted_indices[i]] = 0
            # This logic seems independent of fitness values?
            # Ah, the original code had:
            # if np.max(sorted_fitness) - np.min(sorted_fitness) < 1e-10: s = np.ones...
            # else: ... loop ...
            # So if fitness is diverse, s depends only on RANK.
            
            # Vectorized implementation:
            if fitness_range < 1e-10:
                 s = xp.ones(self.pop_size) / self.pop_size
            # else branch already handled above (s initialized to zeros, first half set based on rank)
            
            # Original code normalization:
            # s = s / (np.sum(s) + 1e-10)  <-- Wait, did original code have this?
            # Let me double check the read_file output.
            # Yes: "s = s / (np.sum(s) + 1e-10)" is there.
            # Wait, if s depends only on rank, why normalize? Maybe to make it a probability?
            # But later it is used as: self.best_position[j] + vb[j] * (s[i] * range_j)
            # So s[i] is a scaling factor.
            # Okay, I will keep normalization.
            # But wait, if s is all zeros (second half), sum is small?
            # First half sum is approx 0.5 * half_pop.
            # Normalization makes s very small (1/pop_size).
            # Original code logic seems to normalize.
            
            # Wait, I should check if I missed something.
            # Original code:
            # if np.max(sorted_fitness) - np.min(sorted_fitness) < 1e-10:
            #    s = np.ones(self.pop_size) / self.pop_size
            # else:
            #    s = np.zeros(self.pop_size)
            #    for i in range(self.pop_size): ...
            #
            # s = s / (np.sum(s) + 1e-10)  <-- This line is OUTSIDE the else block?
            # Yes, indentation suggests it is.
            # So I will keep it.
            
            # But wait, if I use `s[indices_first_half] = 1 - ranks / half_pop`, the values are around 0.5.
            # Sum is large.
            # Normalization makes them small.
            
            # Vectorized s calculation:
            # s is already set for first half.
            # Normalize:
            # s = s / (xp.sum(s) + 1e-10) # Original code logic
            
            # Update positions (Vectorized)
            # Generate random numbers
            rand_vc = xp.random.rand(self.pop_size)
            
            # Condition 1: rand < vc (Oscillation)
            mask_oscillation = rand_vc < vc
            
            # Calculate p for all particles
            # p = tanh(|fitness - best_fitness|)
            p = xp.tanh(xp.abs(fitness - self.best_fitness) + 1e-10)
            
            # Generate vb and vc_vec for all particles
            vb = xp.random.uniform(-a, a, (self.pop_size, self.dim))  # type: ignore # pyright: ignore[reportArgumentType]
            vc_vec = xp.random.uniform(-b, b, (self.pop_size, self.dim))
            
            # Generate r for all particles and dimensions
            r = xp.random.rand(self.pop_size, self.dim)
            
            # Condition 2: r < p (Approach best)
            # p is (pop_size,), broadcast to (pop_size, dim)
            mask_approach_best = r < p[:, None]
            
            # Prepare random indices for A and B
            A_idx = xp.random.randint(0, self.pop_size, (self.pop_size, self.dim))
            B_idx = xp.random.randint(0, self.pop_size, (self.pop_size, self.dim))
            
            # Get positions of A and B
            # Advanced indexing: population[A_idx, arange(dim)]?
            # No, A_idx is (pop_size, dim). We want population[A_idx[i,j], j]
            # We can use xp.take_along_axis or fancy indexing.
            # Or simpler: A_idx = xp.random.randint(0, self.pop_size, self.pop_size) -> (pop_size,)
            # Original code: A_idx = np.random.randint(0, self.pop_size) -> scalar per particle?
            # Original code:
            # for j in range(self.dim):
            #    A_idx = np.random.randint(0, self.pop_size)
            #    B_idx = np.random.randint(0, self.pop_size)
            # So A_idx is different for EACH DIMENSION of EACH PARTICLE.
            # So A_idx shape should be (pop_size, dim).
            
            # To gather values efficiently:
            # We need pos_A[i, j] = population[A_idx[i, j], j]
            # This is tricky to vectorize efficiently without creating a huge index array.
            # But (pop_size, dim) is manageable.
            
            # Create grid of column indices
            col_indices = xp.tile(xp.arange(self.dim), (self.pop_size, 1))
            
            pos_A = self.population[A_idx, col_indices]
            pos_B = self.population[B_idx, col_indices]
            
            # Calculate new positions for all scenarios
            
            # Scenario 1: Random Walk (rand >= vc)
            # new_pos = random
            pos_random = xp.random.uniform(self.lb, self.ub, (self.pop_size, self.dim))  # type: ignore # pyright: ignore[reportArgumentType]
            
            # Scenario 2: Approach Best (rand < vc AND r < p)
            # new_pos = best + vb * (s * range)
            # s is (pop_size,), range is (dim,)
            # s * range -> (pop_size, dim)
            range_vec = self.ub - self.lb
            term2 = vb * (s[:, None] * range_vec)
            pos_approach = self.best_position + term2
            
            # Scenario 3: Wrap around (rand < vc AND r >= p)
            # new_pos = pos_A + vc_vec * (pos_B - current)
            pos_wrap = pos_A + vc_vec * (pos_B - self.population)
            
            # Combine using masks
            # Final logic:
            # if not mask_oscillation: pos_random
            # else:
            #    if mask_approach_best: pos_approach
            #    else: pos_wrap
            
            # Combine approach and wrap first
            pos_oscillation = xp.where(mask_approach_best, pos_approach, pos_wrap)
            
            # Combine with random walk
            # mask_oscillation is (pop_size,), broadcast to (pop_size, dim)
            self.population = xp.where(mask_oscillation[:, None], pos_oscillation, pos_random)
            
            # 边界处理
            self.population = xp.clip(self.population, self.lb, self.ub)
            
            # 重新计算适应度
            fitness = self.fitness_func(self.population, xp)
            sorted_indices = xp.argsort(fitness)
            
            # 更新最优解
            current_best_fitness = fitness[sorted_indices[0]]
            if current_best_fitness < self.best_fitness:
                self.best_fitness = current_best_fitness
                self.best_position = self.population[sorted_indices[0]].copy()
            
            # 记录历史 (转换为 Python list/float 以便 JSON 序列化)
            # 如果是 GPU 数组，需要先转回 CPU (asnumpy)
            if self.use_gpu:
                # 使用 getattr 安全访问 .get() 方法以避免静态类型检查错误
                # 因为静态分析器可能认为 self.best_position 总是 numpy 数组
                
                # 处理 best_fitness
                if hasattr(self.best_fitness, 'get'):
                    best_fit_val = float(getattr(self.best_fitness, 'get')())
                elif hasattr(self.best_fitness, 'item'):
                    best_fit_val = float(self.best_fitness.item())
                else:
                    best_fit_val = float(self.best_fitness)
                    
                # 处理 avg_fitness
                avg_fit_temp = xp.mean(fitness)
                if hasattr(avg_fit_temp, 'get'):
                    avg_fit_val = float(getattr(avg_fit_temp, 'get')())
                elif hasattr(avg_fit_temp, 'item'):
                    avg_fit_val = float(avg_fit_temp.item())
                else:
                    avg_fit_val = float(avg_fit_temp)
                
                # 处理 best_position
                if hasattr(self.best_position, 'get'):
                    best_pos_val = getattr(self.best_position, 'get')().tolist()
                else:
                    best_pos_val = self.best_position.tolist()
                
                # 处理 population
                if hasattr(self.population, 'get'):
                    pop_val = getattr(self.population, 'get')().tolist()
                else:
                    pop_val = self.population.tolist()
            else:
                best_fit_val = float(self.best_fitness)
                avg_fit_val = float(xp.mean(fitness))
                best_pos_val = self.best_position.tolist()
                pop_val = self.population.tolist()
            
            self.history['best_fitness'].append(best_fit_val)
            self.history['avg_fitness'].append(avg_fit_val)
            self.history['best_position'].append(best_pos_val)
            self.history['population'].append(pop_val)
        
        # 最终转换
        if self.use_gpu:
            if hasattr(self.best_position, 'get'):
                self.best_position = getattr(self.best_position, 'get')()
            if hasattr(self.best_fitness, 'get'):
                self.best_fitness = getattr(self.best_fitness, 'get')()
            
        return self.best_position, self.best_fitness, self.history


# 测试函数 (支持向量化和 GPU)
def sphere_function(x, xp=np):
    """球函数 (Sphere Function)"""
    # x shape: (pop_size, dim)
    if x.ndim == 1:
        return xp.sum(x ** 2)
    return xp.sum(x ** 2, axis=1)


def rastrigin_function(x, xp=np):
    """Rastrigin函数"""
    if x.ndim == 1:
        n = len(x)
        return 10 * n + xp.sum(x ** 2 - 10 * xp.cos(2 * xp.pi * x))
    
    n = x.shape[1]
    return 10 * n + xp.sum(x ** 2 - 10 * xp.cos(2 * xp.pi * x), axis=1)


def rosenbrock_function(x, xp=np):
    """Rosenbrock函数"""
    if x.ndim == 1:
        return xp.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)
    
    # x shape (N, D)
    # x[:, 1:] is x_{i+1}, x[:, :-1] is x_i
    return xp.sum(100 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1 - x[:, :-1]) ** 2, axis=1)


def ackley_function(x, xp=np):
    """Ackley函数"""
    if x.ndim == 1:
        n = len(x)
        sum1 = xp.sum(x ** 2)
        sum2 = xp.sum(xp.cos(2 * xp.pi * x))
        return -20 * xp.exp(-0.2 * xp.sqrt(sum1 / n)) - xp.exp(sum2 / n) + 20 + xp.e
    
    n = x.shape[1]
    sum1 = xp.sum(x ** 2, axis=1)
    sum2 = xp.sum(xp.cos(2 * xp.pi * x), axis=1)
    return -20 * xp.exp(-0.2 * xp.sqrt(sum1 / n)) - xp.exp(sum2 / n) + 20 + xp.e


# 可用的测试函数
TEST_FUNCTIONS = {
    'sphere': {
        'func': sphere_function,
        'bounds': [-100, 100],
        'optimum': 0,
        'name': '球函数 (Sphere)'
    },
    'rastrigin': {
        'func': rastrigin_function,
        'bounds': [-5.12, 5.12],
        'optimum': 0,
        'name': 'Rastrigin函数'
    },
    'rosenbrock': {
        'func': rosenbrock_function,
        'bounds': [-5, 10],
        'optimum': 0,
        'name': 'Rosenbrock函数'
    },
    'ackley': {
        'func': ackley_function,
        'bounds': [-32.768, 32.768],
        'optimum': 0,
        'name': 'Ackley函数'
    }
}


if __name__ == '__main__':
    # 简单测试
    print(f"GPU Available: {HAS_CUPY}")
    sma = SlimeMouldAlgorithm(
        fitness_func=sphere_function,
        dim=10,
        pop_size=30,
        max_iter=50,
        lb=-100,
        ub=100,
        use_gpu=True
    )
    
    best_pos, best_fit, history = sma.optimize()
    print(f"最优适应度: {best_fit:.6f}")
    print(f"最优位置: {best_pos}")

