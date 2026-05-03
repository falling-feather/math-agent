import json
import itertools
import numpy as np
from scipy.sparse.csgraph import floyd_warshall
from scipy.sparse import csr_matrix

# 构建场景图：节点编号，边权为移动时间（秒）
def build_scenario_A():
    # 节点：0-左出口，1-右出口，2-房间1，3-房间2，4-房间3，5-房间4，6-房间5，7-房间6
    # 走廊连接：出口0连接房间2,3,4；出口1连接房间5,6,7；中间走廊连通所有房间
    # 距离：走廊总长30m，每个房间门到走廊距离2m，房间大小6x5m，门在走廊侧
    # 简化：节点间距离矩阵（米）
    dist = np.zeros((8,8))
    # 定义坐标：出口0(0,0), 房间2(5,0), 房间3(10,0), 房间4(15,0), 出口1(20,0)
    # 房间5(5,5), 房间6(10,5), 房间7(15,5) 假设走廊宽5m
    coords = {0:(0,0), 1:(20,0), 2:(5,0), 3:(10,0), 4:(15,0), 5:(5,5), 6:(10,5), 7:(15,5)}
    for i in range(8):
        for j in range(8):
            if i != j:
                dist[i,j] = np.sqrt((coords[i][0]-coords[j][0])**2 + (coords[i][1]-coords[j][1])**2)
    # 移动时间 = 距离 / 速度
    speed = 1.5  # m/s
    travel_time = dist / speed
    # 清扫时间：每个房间30m²，基准20s
    sweep_time = np.array([0,0,20,20,20,20,20,20])  # 出口不清扫
    return travel_time, sweep_time, [0,1]  # 起点为两个出口

def build_scenario_B():
    # 两层建筑，每层4个房间，两个楼梯，一个出口
    # 节点：0-出口，1-楼梯1一楼，2-楼梯2一楼，3-房间1-1，4-房间1-2，5-房间1-3，6-房间1-4
    # 7-楼梯1二楼，8-楼梯2二楼，9-房间2-1，10-房间2-2，11-房间2-3，12-房间2-4
    # 距离：层高3m，楼梯水平距离2m，走廊长20m
    coords = {
        0:(10,0), 1:(0,0), 2:(20,0), 3:(5,0), 4:(10,0), 5:(15,0), 6:(20,0),
        7:(0,3), 8:(20,3), 9:(5,3), 10:(10,3), 11:(15,3), 12:(20,3)
    }
    n = len(coords)
    dist = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i,j] = np.sqrt((coords[i][0]-coords[j][0])**2 + (coords[i][1]-coords[j][1])**2)
    speed = 1.5
    travel_time = dist / speed
    sweep_time = np.zeros(n)
    for i in range(3,7): sweep_time[i]=25  # 一楼房间稍大
    for i in range(9,13): sweep_time[i]=25
    return travel_time, sweep_time, [1,2,7]  # 起点为两个楼梯口和二楼楼梯1

def build_scenario_C():
    # 三层建筑，每层6个房间，两个楼梯，一个主入口
    # 节点：0-主入口，1-楼梯1一楼，2-楼梯2一楼，3-房间1-1...8-房间1-6
    # 9-楼梯1二楼，10-楼梯2二楼，11-房间2-1...16-房间2-6
    # 17-楼梯1三楼，18-楼梯2三楼，19-房间3-1...24-房间3-6
    coords = {}
    # 一楼
    coords[0] = (15,0)  # 主入口
    coords[1] = (0,0)   # 楼梯1
    coords[2] = (30,0)  # 楼梯2
    for i in range(6):
        coords[3+i] = (5*i+2.5, 0)
    # 二楼
    coords[9] = (0,3)
    coords[10] = (30,3)
    for i in range(6):
        coords[11+i] = (5*i+2.5, 3)
    # 三楼
    coords[17] = (0,6)
    coords[18] = (30,6)
    for i in range(6):
        coords[19+i] = (5*i+2.5, 6)
    n = len(coords)
    dist = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i,j] = np.sqrt((coords[i][0]-coords[j][0])**2 + (coords[i][1]-coords[j][1])**2)
    speed = 1.5
    travel_time = dist / speed
    sweep_time = np.zeros(n)
    for i in range(3,9): sweep_time[i]=20
    for i in range(11,17): sweep_time[i]=20
    for i in range(19,25): sweep_time[i]=20
    return travel_time, sweep_time, [0,1,2,9]  # 起点：主入口，两个一楼楼梯，二楼楼梯1

# 遗传算法求解多旅行商问题（最小化最大完成时间）
def solve_mTSP(travel_time, sweep_time, starts, pop_size=100, generations=200, mutation_rate=0.1):
    n = len(travel_time)
    room_indices = [i for i in range(n) if sweep_time[i] > 0]  # 需要清扫的房间
    m = len(starts)
    
    # 预计算全源最短路径（虽然图是完全图，但保留以备扩展）
    graph = csr_matrix(travel_time)
    dist_matrix = floyd_warshall(graph, directed=False)
    
    # 适应度函数：给定一个排列（房间顺序），分配给m个旅行商，计算最大完成时间
    def fitness(perm):
        # 将排列分割成m段，每段分配给一个旅行商
        # 使用均匀分割点
        k = len(perm)
        segment_size = k // m
        remainder = k % m
        segments = []
        start_idx = 0
        for i in range(m):
            end_idx = start_idx + segment_size + (1 if i < remainder else 0)
            segments.append(perm[start_idx:end_idx])
            start_idx = end_idx
        
        max_time = 0
        for i, seg in enumerate(segments):
            if not seg:
                continue
            current = starts[i]
            time = 0
            for room in seg:
                time += dist_matrix[current][room]
                time += sweep_time[room]
                current = room
            if time > max_time:
                max_time = time
        return max_time
    
    # 初始种群：随机排列
    population = [np.random.permutation(room_indices).tolist() for _ in range(pop_size)]
    best_perm = None
    best_fit = float('inf')
    
    for gen in range(generations):
        # 评估
        fits = [fitness(ind) for ind in population]
        min_fit_idx = np.argmin(fits)
        if fits[min_fit_idx] < best_fit:
            best_fit = fits[min_fit_idx]
            best_perm = population[min_fit_idx][:]
        
        # 选择：锦标赛
        new_pop = []
        for _ in range(pop_size):
            i, j = np.random.choice(pop_size, 2, replace=False)
            winner = population[i] if fits[i] < fits[j] else population[j]
            new_pop.append(winner[:])
        
        # 交叉：部分映射交叉（PMX）
        for i in range(0, pop_size, 2):
            if np.random.rand() < 0.9:
                p1 = new_pop[i]
                p2 = new_pop[i+1]
                # 随机选择交叉点
                cx1, cx2 = sorted(np.random.choice(len(p1), 2, replace=False))
                # 创建子代
                c1 = [-1]*len(p1)
                c2 = [-1]*len(p1)
                # 复制片段
                c1[cx1:cx2+1] = p1[cx1:cx2+1]
                c2[cx1:cx2+1] = p2[cx1:cx2+1]
                # 填充剩余
                def fill_child(child, parent, other_parent, cx1, cx2):
                    for j in range(len(parent)):
                        if child[j] == -1:
                            val = parent[j]
                            while val in child:
                                idx = other_parent.index(val)
                                val = parent[idx]
                            child[j] = val
                    return child
                c1 = fill_child(c1, p2, p1, cx1, cx2)
                c2 = fill_child(c2, p1, p2, cx1, cx2)
                new_pop[i] = c1
                new_pop[i+1] = c2
        
        # 变异：交换两个位置
        for i in range(pop_size):
            if np.random.rand() < mutation_rate:
                idx1, idx2 = np.random.choice(len(new_pop[i]), 2, replace=False)
                new_pop[i][idx1], new_pop[i][idx2] = new_pop[i][idx2], new_pop[i][idx1]
        
        population = new_pop
    
    # 解码最佳排列得到路径
    perm = best_perm
    k = len(perm)
    segment_size = k // m
    remainder = k % m
    segments = []
    start_idx = 0
    for i in range(m):
        end_idx = start_idx + segment_size + (1 if i < remainder else 0)
        segments.append(perm[start_idx:end_idx])
        start_idx = end_idx
    
    paths = []
    for i, seg in enumerate(segments):
        if not seg:
            paths.append([])
            continue
        current = starts[i]
        path = [current] + seg
        paths.append(path)
    
    return best_fit, paths

# 运行三个场景
results = {}

# 场景A
tt, st, starts = build_scenario_A()
makespan_A, paths_A = solve_mTSP(tt, st, starts, pop_size=100, generations=200)
results['scenario_A'] = {
    'makespan': round(makespan_A, 2),
    'optimal_responders': len(starts),
    'paths': [[int(node) for node in path] for path in paths_A],
    'note': '两名消防员从两端出口开始清扫'
}

# 场景B
tt, st, starts = build_scenario_B()
makespan_B, paths_B = solve_mTSP(tt, st, starts, pop_size=150, generations=300)
results['scenario_B'] = {
    'makespan': round(makespan_B, 2),
    'optimal_responders': len(starts),
    'paths': [[int(node) for node in path] for path in paths_B],
    'note': '三层建筑，三名救援人员从楼梯口开始'
}

# 场景C
tt, st, starts = build_scenario_C()
makespan_C, paths_C = solve_mTSP(tt, st, starts, pop_size=200, generations=400)
results['scenario_C'] = {
    'makespan': round(makespan_C, 2),
    'optimal_responders': len(starts),
    'paths': [[int(node) for node in path] for path in paths_C],
    'note': '四层建筑，四名救援人员从主入口和楼梯开始'
}

# 输出JSON
print(json.dumps(results, indent=2))