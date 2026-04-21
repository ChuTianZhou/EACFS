from typing import Dict, Any

class AgentFactory:
    @staticmethod
    def create_trainer(config: Dict[str, Any]):
        from models.ctde_trainer import CTDETrainer
        trainer = CTDETrainer(config)
        return trainer


