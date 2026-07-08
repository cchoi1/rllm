import ray
ray.init()

@ray.remote
def where():
    import rllm
    import rllm.trainer.verl.agent_workflow_trainer as m
    return rllm.__file__, m.__file__

print(ray.get(where.remote()))
