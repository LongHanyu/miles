"""Reuse the native symmetric EP pool across variable-length RL microbatches."""

from dmodel.operators.registry import DispatchRegistry


def install_streaming_ep_bounded_rows() -> None:
    from dmodel.parallelism import fp8_streaming_expert_parallel as fp8
    from dmodel.parallelism import streaming_expert_parallel as ep

    native = ep._streaming_expert_forward
    snapshot = ep._GroupPipeline._snapshot_plan
    restore = ep._GroupPipeline._restore_plan

    def snapshot_rows(self):
        return snapshot(self), self.output_rows

    def restore_rows(self, saved):
        plan, self.output_rows = saved
        restore(self, plan)

    def forward(module, routed_input, counts, device_mesh, *, buffer_size_mb, **options):
        selection = DispatchRegistry.session.selections.get("parallelism.expert_dispatch")
        bound = selection.options.get("max_output_rows") if selection else None
        if bound is not None:
            rows = routed_input.shape[0]
            if not 0 <= rows <= bound or bound < 1:
                raise ValueError(f"routed rows {rows} exceed configured capacity {bound}")
            # All peers reserve the same return capacity on first use. The native
            # forward then finds this same allocation with the actual row count.
            buffer = ep._get_buffer(device_mesh.get_group(), routed_input.shape[1], counts.numel(),
                                    routed_input.dtype, routed_input.device, buffer_size_mb, bound)
            if buffer.return_rows != bound:
                raise ValueError("streaming EP return capacity changed after initialization")
            pipeline = getattr(module, "_streaming_group_pipeline", None)
            if pipeline is not None:
                config = module._streaming_group_config
                module._streaming_group_config = (config[0], rows, *config[2:])
                pipeline.output_rows = rows
        return native(module, routed_input, counts, device_mesh, buffer_size_mb=buffer_size_mb, **options)

    ep._GroupPipeline._snapshot_plan = snapshot_rows
    ep._GroupPipeline._restore_plan = restore_rows
    ep._streaming_expert_forward = fp8._streaming_expert_forward = forward
