import argparse
import os
from typing import Dict, Any


class Config:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description='基于多智能体强化学习通讯的特征选择算法')
        self._setup_arguments()
        self.config = self._parse_arguments()
    
    def _setup_arguments(self):
        self.parser.add_argument('--data_path', type=str, required=True, 
                                help='数据文件路径 (CSV格式)')
        self.parser.add_argument('--test_size', type=float, default=0.2,
                                help='测试集比例')
        self.parser.add_argument('--random_state', type=int, default=42,
                                help='随机种子')
        self.parser.add_argument('--n_groups', type=int, default=None,
                                help='特征分组数量 (None=自动计算为特征总数的1/10)')
        self.parser.add_argument('--n_agents', type=int, default=5,
                                help='智能体数量')
        self.parser.add_argument('--n_episodes', type=int, default=1000,
                                help='训练回合数')
        self.parser.add_argument('--max_steps', type=int, default=50,
                                help='每回合最大步数')
        
        # 强化学习参数
        RL_PARAMS = {
            'learning_rate': 0.001,
            'gamma': 0.99,
            'epsilon': 0.1,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01,
            'batch_size': 32,
            'memory_size': 5000,
            'target_update_freq': 100,
        }
        
        # 神经网络参数
        self.parser.add_argument('--hidden_size', type=int, default=128,
                                help='隐藏层大小')
        # 观测编码器已被删除，直接使用特征数据
        self.parser.add_argument('--n_layers', type=int, default=2,
                                help='神经网络层数')
        self.parser.add_argument('--state_dim', type=int, default=56,
                                help='状态维度 (7*8=56)')

        self.parser.add_argument('--rf_n_estimators', type=int, default=100,
                                help='随机森林树的数量')
        self.parser.add_argument('--rf_max_depth', type=int, default=10,
                                help='随机森林最大深度')
        self.parser.add_argument('--rf_random_state', type=int, default=42,
                                help='随机森林随机种子')
        self.parser.add_argument('--rf_use_gpu', action='store_true', default=False,
                                help='是否使用GPU加速随机森林 (已迁移至CPU)')
        self.parser.add_argument('--column_ae_encoding_dim', type=int, default=7,
                                help='列级自编码器编码维度（建议为 7）')
        self.parser.add_argument('--column_ae_hidden_sizes', nargs='+', type=int,
                                default=[128, 64],
                                help='列级自编码器隐藏层大小列表')
        self.parser.add_argument('--column_ae_dropout', type=float, default=0.1,
                                help='列级自编码器Dropout率')
        self.parser.add_argument('--column_ae_epochs', type=int, default=200,
                                help='列级自编码器每列训练轮数')
        self.parser.add_argument('--column_ae_lr', type=float, default=1e-3,
                                help='列级自编码器学习率')
        self.parser.add_argument('--column_ae_weight_decay', type=float, default=0.0,
                                help='列级自编码器权重衰减')
        self.parser.add_argument('--column_ae_noise_std', type=float, default=0.0,
                                help='列级自编码器输入噪声标准差（数据增强）')

        self.parser.add_argument('--update_freq', type=int, default=4,
                                help='网络更新频率')
        self.parser.add_argument('--target_update_freq', type=int, default=100,
                                help='目标网络更新频率')
        self.parser.add_argument('--eval_freq', type=int, default=50,
                                help='评估频率')
        self.parser.add_argument('--save_freq', type=int, default=100,
                                help='模型保存频率')
        self.parser.add_argument('--print_step_breakdown_freq', type=int, default=5,
                                help='每多少个Episode打印一次步级奖励明细 (0/负数=不打印)')
        
        # 设备参数
        self.parser.add_argument('--device', type=str, default='cpu',
                                choices=['auto', 'cuda', 'cpu'],
                                help='计算设备 (已强制迁移至CPU)')
        
        # 输出参数
        self.parser.add_argument('--log_dir', type=str, default='results',
                                help='日志目录')
        self.parser.add_argument('--model_dir', type=str, default='models',
                                help='模型保存目录')
        self.parser.add_argument('--verbose', type=int, default=1,
                                help='详细输出级别')

        # 强化学习参数
        self.parser.add_argument('--learning_rate', type=float, default=RL_PARAMS['learning_rate'],
                                help='学习率')
        self.parser.add_argument('--gamma', type=float, default=RL_PARAMS['gamma'],
                                help='折扣因子')
        self.parser.add_argument('--epsilon', type=float, default=RL_PARAMS['epsilon'],
                                help='探索率')
        self.parser.add_argument('--epsilon_decay', type=float, default=RL_PARAMS['epsilon_decay'],
                                help='探索率衰减')
        self.parser.add_argument('--epsilon_min', type=float, default=RL_PARAMS['epsilon_min'],
                                help='最小探索率')
        self.parser.add_argument('--epsilon_min_floor', type=float, default=0.08,
                                help='探索率地板值')
        self.parser.add_argument('--epsilon_decay_episodes', type=int, default=None,
                                help='epsilon衰减的episode数（默认为总episode数）')
        self.parser.add_argument('--batch_size', type=int, default=RL_PARAMS['batch_size'],
                                help='批次大小')
        self.parser.add_argument('--memory_size', type=int, default=RL_PARAMS['memory_size'],
                                help='经验回放缓冲区大小')
        self.parser.add_argument('--w_delta', type=float, default=1.0,
                                help='准确率增量权重 (0.5-2.0)')
        self.parser.add_argument('--w_acc', type=float, default=0.25,
                                help='当前准确率权重 (0.1-0.5)')
        self.parser.add_argument('--w_local', type=float, default=0.5,
                                help='局部惩罚基础权重 (0.3-0.8)')
        self.parser.add_argument('--w_redundancy', type=float, default=0.3,
                                help='冗余惩罚权重 (0.2-0.6)')

        self.parser.add_argument('--w_size', type=float, default=0.5,
                                help='即时规模惩罚权重 (0.1-1.0)')
        
        # DQN特征转移策略参数
        self.parser.add_argument('--dqn_hidden_dim', type=int, default=256,
                                help='DQN转移网络隐藏层维度')
        self.parser.add_argument('--dqn_lr', type=float, default=0.001,
                                help='DQN转移网络学习率')
        self.parser.add_argument('--dqn_gamma', type=float, default=0.99,
                                help='DQN转移网络折扣因子')
        self.parser.add_argument('--dqn_epsilon', type=float, default=0.1,
                                help='DQN转移网络探索率')
        self.parser.add_argument('--dqn_epsilon_min', type=float, default=0.01,
                                help='DQN转移网络最小探索率')
        self.parser.add_argument('--dqn_epsilon_decay', type=float, default=0.995,
                                help='DQN转移网络探索率衰减')
        self.parser.add_argument('--dqn_batch_size', type=int, default=32,
                                help='DQN转移网络批次大小')
        self.parser.add_argument('--dqn_replay_size', type=int, default=10000,
                                help='DQN转移网络经验回放缓冲区大小')
        self.parser.add_argument('--dqn_target_update_freq', type=int, default=100,
                                help='DQN转移网络目标网络更新频率')
        
        # 训练参数
        self.parser.add_argument('--actor_loss_scale', type=float, default=10.0,
                                help='Actor损失放大因子，防止梯度消失')
        

        self.parser.add_argument('--critic_lr', type=float, default=0.001,
                                help='全局评论家学习率')

        self.parser.add_argument('--lambda_coordination', type=float, default=0.05,
                                help='协调损失权重')
        self.parser.add_argument('--entropy_coef', type=float, default=0.01,
                                help='熵正则化系数')
        
        # CTDE目标网络更新参数
        self.parser.add_argument('--target_update_tau', type=float, default=0.01,
                                help='目标网络软更新系数')
        

    
    def _parse_arguments(self) -> Dict[str, Any]:
        """解析命令行参数"""
        args = self.parser.parse_args()
        
        # 转换为字典
        config = vars(args)
        
        # 设置设备
        # 强制使用 CPU
        config['device'] = 'cpu'
        print(f"项目已迁移至 CPU，强制使用设备: {config['device']}")
        
        # 如果是 auto 或者是 cuda，提示用户
        if args.device in ['auto', 'cuda']:
            print(f"提示: 用户请求使用 {args.device}，但项目已配置为仅使用 CPU 计算。")
        
        # 创建必要的目录
        os.makedirs(config['log_dir'], exist_ok=True)
        os.makedirs(config['model_dir'], exist_ok=True)
        os.makedirs('data', exist_ok=True)
        
        return config
    
    def get(self, key: str, default=None):
        """获取配置值"""
        return self.config.get(key, default)
    
    def __getitem__(self, key: str):
        """字典式访问"""
        return self.config[key]
    
    def __contains__(self, key: str):
        """检查键是否存在"""
        return key in self.config
    
    def print_config(self):
        """打印配置信息"""
        print("=" * 50)
        print("配置参数:")
        print("=" * 50)
        for key, value in self.config.items():
            print(f"{key}: {value}")
        print("=" * 50)


def get_config() -> Dict[str, Any]:
    """获取配置实例"""
    config = Config()
    return config.config


if __name__ == "__main__":
    # 测试配置
    config = get_config()
    config_obj = Config()
    config_obj.print_config() 