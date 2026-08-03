"""Route requests to local vLLM workers to minimize cross-node video transfers."""

import logging
import os
from uuid import uuid4

import ray

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopManager,
    AgentLoopWorker,
    AsyncLLMServerManager,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _server_node_ip(server_id: str) -> str:
    """从 server 地址(如 'JUDGE_HOST:PORT' 或 '[::1]:8000')提取 node IP。

    server 地址由 vllm_async_server.py:132 经 ray.util.get_node_ip_address().strip('[]') 生成,
    再附 ':port'。IPv4 用最后一个 ':' rsplit; IPv6 形如 '[addr]:port' 取 ']' 前。
    """
    if server_id.startswith("["):
        # IPv6: [addr]:port
        return server_id[1 : server_id.index("]")]
    return server_id.rsplit(":", 1)[0]


class NodeLocalLLMServerManager(AsyncLLMServerManager):
    """只路由到与本 worker 同节点的 vLLM server 的 server manager。

    - 节点本地: 用本 worker 的 node IP 过滤 server, 仅在本地子集内选 -> 不跨节点传 video 张量。
    - 最少 in-flight: 在本地子集内按本 worker 维护的 in-flight 计数选最闲 server。
    - sticky session: 同 request_id(同一条 multi-turn 对话)复用同一 server, 命中 vLLM prefix cache。
    全局 GlobalRequestLoadBalancer 仍被构造(避免改父类初始化), 但不参与路由决策。
    """

    def __init__(self, config, servers, load_balancer_handle):
        super().__init__(config, servers, load_balancer_handle)
        node_ip = ray.util.get_node_ip_address().strip("[]")
        # 本节点 server 子集
        self._local_server_ids = [
            sid for sid in self._server_id_to_handle if _server_node_ip(sid) == node_ip
        ]
        if not self._local_server_ids:
            # 兜底: 本节点无 server(不该发生于 TP=1/每节点有 server 的配置)则退回全部 server,
            # 行为等价默认全局路由, 不致崩。
            logger.warning(
                "NodeLocalLLMServerManager: no local server; "
                "falling back to all %d servers (cross-node transfer not avoided).",
                len(self._server_id_to_handle),
            )
            self._local_server_ids = list(self._server_id_to_handle)
        # 本 worker 内的 in-flight 计数与 sticky 映射(替代全局 LB 的对应状态)
        self._local_inflight: dict[str, int] = {sid: 0 for sid in self._local_server_ids}
        self._sticky: dict[str, str] = {}
        # 用 warning 级别确保在 VERL_LOGGING_LEVEL=WARN 默认下也可见(确认 node-local 已生效)
        logger.warning(
            "NodeLocalLLMServerManager on this node: %d local servers / %d total.",
            len(self._local_server_ids),
            len(self._server_id_to_handle),
        )

    async def _acquire_server(self, request_id: str) -> tuple[str, ray.actor.ActorHandle]:
        # sticky: 同一对话复用同 server(turn-1/turn-2 命中 prefix cache)
        server_id = self._sticky.get(request_id)
        if server_id is None:
            # 本地子集内选最少 in-flight
            server_id = min(self._local_inflight, key=self._local_inflight.get)
            self._sticky[request_id] = server_id
        self._local_inflight[server_id] += 1
        handle = self._server_id_to_handle.get(server_id)
        if handle is None:
            raise RuntimeError("Unknown server in node-local routing")
        return server_id, handle

    def _release_server(self, server_id: str) -> None:
        # 维护本地 in-flight 计数(下溢保护)
        if server_id in self._local_inflight and self._local_inflight[server_id] > 0:
            self._local_inflight[server_id] -= 1


class NodeLocalAgentLoopWorker(AgentLoopWorker):
    """预置 NodeLocalLLMServerManager 的 AgentLoopWorker。

    AgentLoopWorker.__init__ 用 `if not hasattr(self, 'server_manager')` 守卫(agent_loop.py:512),
    故在 super().__init__ 前先建好 server_manager 即可生效, 无需改父类。
    """

    def __init__(
        self,
        config,
        servers,
        load_balancer_handle,
        teacher_servers=None,
        teacher_load_balancer_handle=None,
        reward_loop_worker_handles=None,
    ):
        # 提前建本地路由 server_manager; 父类 __init__ 检测到已存在则跳过默认构造。
        self.server_manager = NodeLocalLLMServerManager(
            config,
            servers,
            load_balancer_handle=load_balancer_handle,
        )
        super().__init__(
            config,
            servers,
            load_balancer_handle,
            teacher_servers,
            teacher_load_balancer_handle,
            reward_loop_worker_handles,
        )


class NodeLocalAgentLoopManager(AgentLoopManager):
    """用 NodeLocalAgentLoopWorker 替换默认 worker 类的 AgentLoopManager。

    AgentLoopManager.__init__ 用 `if not hasattr(self, 'agent_loop_workers_class')` 守卫
    (agent_loop.py:1210), 故在 super().__init__ 前设好该属性即可, 无需改父类。
    经 actor_rollout_ref.rollout.agent.agent_loop_manager_class 注入。
    """

    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = ray.remote(NodeLocalAgentLoopWorker)
        super().__init__(*args, **kwargs)

    async def _init_agent_loop_workers(self):
        """Place workers on nodes running model servers when possible."""
        self.agent_loop_workers = []
        num_workers = self.rollout_config.agent.num_workers
        load_balancer_handle = self.global_load_balancer
        servers = list(zip(self.server_addresses, self.server_handles, strict=True))

        if self.distillation_enabled:
            teacher_servers = {
                key: list(
                    zip(
                        self.teacher_model_manager.server_addresses[key],
                        self.teacher_model_manager.server_handles[key],
                        strict=True,
                    )
                )
                for key in self.teacher_model_manager.server_addresses
            }
            teacher_load_balancer_handle = dict(self.teacher_model_manager.load_balancer_handle)
        else:
            teacher_servers = None
            teacher_load_balancer_handle = None

        # ★ 关键: 只选"有 vLLM server 的节点"作为 round-robin 池(排除 head 等无 server 的 CPU 节点)。
        server_ips = {_server_node_ip(addr) for addr in self.server_addresses}
        alive_cpu_nodes = [
            node for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0
        ]
        node_ids = [n["NodeID"] for n in alive_cpu_nodes if n.get("NodeManagerAddress") in server_ips]
        if not node_ids:
            # 兜底: IP 映射意外失败时退回父类原行为(全部 CPU 节点)。
            logger.warning(
                "NodeLocal placement: no matching server node; "
                "falling back to ALL %d CPU nodes.",
                len(alive_cpu_nodes),
            )
            node_ids = [n["NodeID"] for n in alive_cpu_nodes]
        logger.warning(
            "NodeLocal placement: %d AgentLoopWorker(s) over %d server-bearing node(s) "
            "(filtered from %d alive CPU nodes).",
            num_workers,
            len(node_ids),
            len(alive_cpu_nodes),
        )

        for i in range(num_workers):
            node_id = node_ids[i % len(node_ids)]
            self.agent_loop_workers.append(
                self.agent_loop_workers_class.options(
                    name=f"agent_loop_worker_{i}" + f"_{uuid4().hex[:8]}",
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=True
                    ),
                ).remote(
                    self.config,
                    servers,
                    load_balancer_handle,
                    teacher_servers,
                    teacher_load_balancer_handle,
                    self.reward_loop_worker_handles,
                )
            )
