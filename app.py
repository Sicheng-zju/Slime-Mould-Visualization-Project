"""
Flask Web服务 - 黏菌算法可视化
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
from slime_mould_algorithm import SlimeMouldAlgorithm, TEST_FUNCTIONS
from physarum_simulation import PhysarumSimulation
import json
import base64
import io

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# Store simulation instances
# Key: session_id (or simple global for single user demo), Value: PhysarumSimulation instance
simulations = {}

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/api/functions', methods=['GET'])
def get_functions():
    """获取可用的测试函数列表"""
    functions = {}
    for key, value in TEST_FUNCTIONS.items():
        functions[key] = {
            'name': value['name'],
            'bounds': value['bounds'],
            'optimum': value['optimum']
        }
    return jsonify(functions)


@app.route('/api/optimize', methods=['POST'])
def optimize():
    """执行优化算法"""
    try:
        data = request.json
        if data is None:
            return jsonify({'error': '请求数据为空'}), 400
        
        # 获取参数
        function_name = data.get('function', 'sphere')
        dim = int(data.get('dim', 2))
        pop_size = int(data.get('pop_size', 30))
        max_iter = int(data.get('max_iter', 100))
        use_gpu = bool(data.get('use_gpu', False))
        
        # 参数验证
        if function_name not in TEST_FUNCTIONS:
            return jsonify({'error': '未知的测试函数'}), 400
        
        if dim not in [2, 3]:
            return jsonify({'error': '维度必须是2或3'}), 400
        
        if pop_size < 5 or pop_size > 10000:
            return jsonify({'error': '种群大小必须在5-10000之间'}), 400
        
        if max_iter < 10 or max_iter > 1000:
            return jsonify({'error': '最大迭代次数必须在10-1000之间'}), 400
        
        # 获取测试函数
        test_func = TEST_FUNCTIONS[function_name]
        bounds = test_func['bounds']
        
        # 创建算法实例
        sma = SlimeMouldAlgorithm(
            fitness_func=test_func['func'],
            dim=dim,
            pop_size=pop_size,
            max_iter=max_iter,
            lb=bounds[0],
            ub=bounds[1],
            use_gpu=use_gpu
        )
        
        # 执行优化
        best_position, best_fitness, history = sma.optimize()
        
        # 准备返回数据
        result = {
            'success': True,
            'best_fitness': float(best_fitness),
            'best_position': best_position.tolist(),
            'history': {
                'best_fitness': history['best_fitness'],
                'avg_fitness': history['avg_fitness'],
                'iterations': list(range(len(history['best_fitness'])))
            },
            'function_info': {
                'name': test_func['name'],
                'optimum': test_func['optimum']
            }
        }
        
        # 如果是2D问题，返回最终种群位置用于可视化
        if dim == 2:
            result['final_population'] = history['population'][-1]
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/optimize_steps', methods=['POST'])
def optimize_steps():
    """逐步执行优化（返回每次迭代的详细信息）"""
    try:
        data = request.json
        if data is None:
            return jsonify({'error': '请求数据为空'}), 400
        
        function_name = data.get('function', 'sphere')
        dim = int(data.get('dim', 2))
        pop_size = int(data.get('pop_size', 30))
        max_iter = int(data.get('max_iter', 50))
        use_gpu = bool(data.get('use_gpu', False))
        
        if function_name not in TEST_FUNCTIONS:
            return jsonify({'error': '未知的测试函数'}), 400
            
        if dim not in [2, 3]:
            return jsonify({'error': '维度必须是2或3'}), 400
            
        if pop_size < 5 or pop_size > 10000:
            return jsonify({'error': '种群大小必须在5-10000之间'}), 400
        
        test_func = TEST_FUNCTIONS[function_name]
        bounds = test_func['bounds']
        
        sma = SlimeMouldAlgorithm(
            fitness_func=test_func['func'],
            dim=dim,
            pop_size=pop_size,
            max_iter=max_iter,
            lb=bounds[0],
            ub=bounds[1],
            use_gpu=use_gpu
        )
        
        best_position, best_fitness, history = sma.optimize()
        
        # 返回完整历史记录
        result = {
            'success': True,
            'best_fitness': float(best_fitness),
            'best_position': best_position.tolist(),
            'history': history,
            'function_info': {
                'name': test_func['name'],
                'optimum': test_func['optimum'],
                'bounds': bounds
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/physarum/init', methods=['POST'])
def physarum_init():
    """Initialize Physarum Simulation"""
    try:
        data = request.json
        if data is None:
            return jsonify({'error': 'No data provided'}), 400
            
        width = int(data.get('width', 512))
        height = int(data.get('height', 512))
        pop_size = int(data.get('pop_size', 5000))
        use_gpu = bool(data.get('use_gpu', False))
        
        # Advanced parameters
        sensor_angle = float(data.get('sensor_angle', 45)) * np.pi / 180.0
        turn_angle = float(data.get('turn_angle', 45)) * np.pi / 180.0
        sensor_dist = float(data.get('sensor_dist', 9.0))
        step_size = float(data.get('step_size', 1.0))
        decay_factor = float(data.get('decay_factor', 0.9))
        
        # Create new simulation
        sim = PhysarumSimulation(
            width=width,
            height=height,
            pop_size=pop_size,
            sensor_angle=sensor_angle,
            turn_angle=turn_angle,
            sensor_dist=sensor_dist,
            step_size=step_size,
            decay_factor=decay_factor,
            use_gpu=use_gpu
        )
        
        # Store in global dict (using 'default' key for simplicity in this demo)
        simulations['default'] = sim
        
        return jsonify({'success': True, 'message': 'Simulation initialized'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/physarum/step', methods=['GET'])
def physarum_step():
    """Step simulation and return trail map image"""
    try:
        if 'default' not in simulations:
            return jsonify({'error': 'Simulation not initialized'}), 400
            
        sim = simulations['default']
        trail_map = sim.step()
        
        # Convert trail map to image
        # Normalize to 0-255
        # trail_map is float32
        
        # Get CPU array
        if sim.use_gpu:
            # Use getattr to avoid static analysis errors
            if hasattr(trail_map, 'get'):
                arr = getattr(trail_map, 'get')()
            else:
                arr = trail_map
        else:
            arr = trail_map
            
        # Normalize for display
        # Log scale or linear? Linear is fine for trails.
        # Clip to 0-255 range (assuming deposit is additive)
        # We might need to scale it.
        # Let's just clip and cast.
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        
        # Create simple PGM/PPM or raw bytes?
        # Or use PIL to save as PNG
        # Since we don't have PIL in requirements, let's send raw bytes or simple JSON?
        # Sending 512x512 bytes is 256KB. JSON overhead is high.
        # Let's return binary data.
        
        return arr.tobytes(), 200, {'Content-Type': 'application/octet-stream'}
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 50)
    print("黏菌算法可视化Web服务")
    print("=" * 50)
    print("服务地址: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)
