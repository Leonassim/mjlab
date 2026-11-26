"""Events of the H1 velocity task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import requires_model_fields

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields("geom_solref")
def sole_contact_stiffness(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  geom_names: tuple[str, ...],
  timeconst_range: tuple[float, float],
  entity_name: str = "robot",
) -> None:
  """Contact stiffness of the soles (solref time constant), one draw per robot.
  The soles have contact priority over the floor, so theirs is used."""
  ids = [env.sim.mj_model.geom(f"{entity_name}/{g}").id for g in geom_names]
  ids_t = torch.tensor(ids, device=env.device)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  lo, hi = timeconst_range
  tc = lo + (hi - lo) * torch.rand(len(env_ids), 1, device=env.device)
  env.sim.model.geom_solref[env_ids[:, None], ids_t, 0] = tc
