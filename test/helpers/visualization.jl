# Inspect rendered strings independently of the number of layout/plot objects.
# Native batching may change those objects; literal text and coordinates must not.
function visual_text_records(fig, M)
    records = NamedTuple[]
    function visit(scene)
        for p in scene.plots
            p isa M.Text || continue
            strings = p.input_text[]
            for (i,text) in enumerate(strings)
                attr(name) = begin
                    v = getproperty(p,name)[]
                    v isa AbstractVector && !(v isa M.Makie.StaticVector) ? v[i] : v
                end
                push!(records,(;text=string(text),plot=p,index=i,position=p[1][][i],
                    fontsize=attr(:fontsize),font=attr(:font),color=attr(:color)))
            end
        end
        foreach(visit,scene.children)
    end
    visit(fig.scene)
    return records
end

# Deliver the second input while the first selection is still being drawn.
# The viewer must accept both inputs without queuing its own control updates.
function check_slider_during_refresh(M, ui, slider, first_value, last_value)
    V = TamerOp.Visualization
    before = V.inspection_summary(ui.session).requests
    sent = Ref(false)
    listener = M.on(ui.readout) do _
        if !sent[]
            sent[] = true
            slider.value[] = last_value
        end
        nothing
    end
    try
        slider.value[] = first_value
        wait(ui.session.requests.task)
    finally
        M.off(listener)
    end
    after = V.inspection_summary(ui.session)
    @test sent[]
    @test after.requests.submitted == before.submitted + 2
    @test after.requests.committed == before.committed + 2
    @test isempty(after.listener_errors)
    @test slider.value[] == last_value
end
