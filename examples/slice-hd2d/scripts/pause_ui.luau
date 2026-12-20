--!strict

local PAUSE_SFX: number = tethys.audio.cue_id("assets/audio/pause.wav")

local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
	local toggle: boolean = tethys.ui.action_just_pressed("ui_cancel") or tethys.input.just_pressed("pause")
	if not toggle then
		return
	end

	world:query({ "GameState" }, function(batch)
		local gs_buf: buffer = batch.GameState.buffer
		local gs_stride: number = batch.GameState.stride
		local paused_off: number = batch.GameState.offsets.paused

		for i = 0, batch.count - 1 do
			local base: number = i * gs_stride
			local cur_paused: number = buffer.readu8(gs_buf, base + paused_off)
			local next_paused: number = if cur_paused == 0 then 1 else 0
			buffer.writeu8(gs_buf, base + paused_off, next_paused)
			cmd:set_ui_visible("PauseModal", next_paused == 1)
			cmd:emit_audio(PAUSE_SFX, 0.0, 0.0, 0.0)
		end
	end)
end

return M
