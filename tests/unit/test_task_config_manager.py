import numpy as np
import pytest

from internutopia.core.config import Config, ObjectCfg, RobotCfg, TaskCfg
from internutopia.core.config.distribution import RayDistributionCfg
from internutopia.core.config.robot import ControllerCfg
from internutopia.core.task_config_manager.distributed import (
    DistributedTaskConfigManager,
)
from internutopia.core.task_config_manager.local import LocalTaskConfigManager


@pytest.fixture
def task_template():
    return TaskCfg(
        type='FiniteStepTask',
        robots=[
            RobotCfg(
                name='robot',
                type='Robot',
                prim_path='/robot',
                position=(1.0, 2.0, 3.0),
                controllers=[ControllerCfg(name='controller', type='Controller', gains=[1.0, 2.0])],
            )
        ],
        objects=[ObjectCfg(name='box', type='Cube', prim_path='/box', position=(4.0, 5.0, 6.0))],
        metadata={'notes': []},
    )


@pytest.fixture(params=[LocalTaskConfigManager, DistributedTaskConfigManager])
def make_manager(request):
    def create(config):
        if request.param is DistributedTaskConfigManager:
            config = config.distribute(RayDistributionCfg(proc_num=2))
        return request.param(config)

    return create


def test_repeated_template_gets_one_environment_offset(task_template, make_manager):
    before = task_template.model_dump()
    manager = make_manager(Config(env_num=4, env_offset_size=10.0, task_configs=[task_template] * 4))
    episodes = [manager.get_next() for _ in range(4)]

    for _, env_id, offset, episode in episodes:
        assert episode.robots[0].name == f'robot_{env_id}'
        assert episode.objects[0].name == f'box_{env_id}'
        assert episode.robots[0].prim_path == f'/World/env_{env_id}/robots/robot'
        assert episode.objects[0].prim_path == f'/World/env_{env_id}/objects/box'
        np.testing.assert_allclose(episode.robots[0].position, np.array([1.0, 2.0, 3.0]) + offset)
        np.testing.assert_allclose(episode.objects[0].position, np.array([4.0, 5.0, 6.0]) + offset)
        assert episode is not task_template
    assert len({id(episode) for _, _, _, episode in episodes}) == 4
    assert task_template.model_dump() == before


def test_reusing_environment_does_not_mutate_previous_episode(task_template, make_manager):
    manager = make_manager(Config(env_num=2, env_offset_size=10.0, task_configs=[task_template] * 3))
    manager.get_next()
    _, env_id, offset, previous = manager.get_next()
    previous_state = previous.model_dump()
    _, next_env_id, next_offset, episode = manager.get_next(env_id)

    assert next_env_id == env_id
    assert next_offset == offset
    assert episode.robots[0].name == f'robot_{env_id}'
    assert episode.robots[0].prim_path == f'/World/env_{env_id}/robots/robot'
    assert previous.model_dump() == previous_state
    assert episode is not previous
    np.testing.assert_allclose(episode.robots[0].position, np.array([1.0, 2.0, 3.0]) + offset)


def test_config_can_initialize_a_second_manager(task_template, make_manager):
    config = Config(task_configs=[task_template])
    first = make_manager(config).get_next()[3]
    first_state = first.model_dump()
    second = make_manager(config).get_next()[3]

    assert first is not second
    assert first.model_dump() == first_state
    assert second.model_dump() == first_state
    assert config.task_configs[0].robots[0].name == 'robot'
    assert config.task_configs[0].robots[0].prim_path == '/robot'


def test_episode_changes_do_not_leak_to_nested_template_data(task_template, make_manager):
    manager = make_manager(Config(env_num=2, task_configs=[task_template] * 2))
    first = manager.get_next()[3]
    first.metadata['notes'].append('episode-local')
    first.robots[0].controllers[0].gains[0] = 9.0
    second = manager.get_next()[3]

    assert task_template.metadata['notes'] == []
    assert task_template.robots[0].controllers[0].gains == [1.0, 2.0]
    assert second.metadata['notes'] == []
    assert second.robots[0].controllers[0].gains == [1.0, 2.0]


def test_distinct_tasks_with_shared_assets_remain_independent(task_template, make_manager):
    other = TaskCfg(type='FiniteStepTask', robots=task_template.robots, objects=task_template.objects)
    manager = make_manager(Config(env_num=2, task_configs=[task_template, other]))
    first = manager.get_next()[3]
    second = manager.get_next()[3]

    assert first.robots[0].name == 'robot_0'
    assert second.robots[0].name == 'robot_1'
    assert first.robots[0] is not second.robots[0]
    assert first.objects[0] is not second.objects[0]


def test_task_subclass_and_empty_asset_lists_are_preserved(make_manager):
    class CustomTaskCfg(TaskCfg):
        max_steps: int = 12

    template = CustomTaskCfg(type='CustomTask')
    manager = make_manager(Config(task_configs=[template]))
    episode = manager.get_next()[3]

    assert isinstance(episode, CustomTaskCfg)
    assert episode.max_steps == 12
    assert episode.robots == []
    assert episode.objects == []
    assert manager.get_next(0)[3] is None


def test_distributed_runners_get_independent_task_configs(task_template):
    config = Config(env_num=1, task_configs=[task_template] * 2).distribute(RayDistributionCfg(proc_num=2))
    manager = DistributedTaskConfigManager(config)
    first = manager.get_next(runner_id=0)[3]
    first_state = first.model_dump()
    second = manager.get_next(runner_id=1)[3]

    assert first is not second
    assert first.model_dump() == first_state
    assert second.model_dump() == first_state
    assert manager.active_task_configs[0][0] is first
    assert manager.active_task_configs[1][0] is second
