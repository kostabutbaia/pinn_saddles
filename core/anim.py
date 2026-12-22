import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter

def create_anim_gif(name: str, frames, ymin: float = None, ymax: float = None) -> None:
    # 1. Clear any leftover figures in memory from previous runs
    plt.close('all') 
    
    fig, ax_plot = plt.subplots(1, 1, figsize=(5, 5))
    ax_plot.grid(True)
    
    # Initialize the line using the first frame's data
    line, = ax_plot.plot(
        frames[0][0], frames[0][1], 
        'k-', marker='v', markerfacecolor='blue', markeredgewidth=0, label='Model'
    )
    
    # 2. Check if the user specified Y-axis limits
    if ymin is not None or ymax is not None:
        # If user provided custom limits, use them (or fallback to current autoscale limits if only one is provided)
        current_ymin, current_ymax = ax_plot.get_ylim()
        ax_plot.set_ylim(
            ymin if ymin is not None else current_ymin,
            ymax if ymax is not None else current_ymax
        )
        # Still autoscale the X axis dynamically
        ax_plot.relim()
        ax_plot.autoscale_view(scaley=False) # Tell it NOT to overwrite our custom Y limits
    else:
        # If no arguments were passed, automatically adjust both X and Y bounds based on data
        ax_plot.relim()
        ax_plot.autoscale_view()
    
    ax_plot.set_title(name)
    fig.tight_layout(pad=2)
    
    # 3. Lowered FPS to a realistic standard for GIFs
    writer = PillowWriter(fps=15) 

    # Create the text element once outside the loop
    label = fig.text(0.95, 0.02, '', ha='right', va='bottom')

    with writer.saving(fig, f'{name}.gif', dpi=100):
        for i, frame in enumerate(frames):
            line.set_data(frame[0], frame[1])
            label.set_text(f'frame={i}')
            
            # 4. Use draw_artist blitting to make frame generation vastly faster
            fig.canvas.draw_idle() 
            writer.grab_frame()
            
    # 5. Completely close the figure to free up system memory
    plt.close(fig)
