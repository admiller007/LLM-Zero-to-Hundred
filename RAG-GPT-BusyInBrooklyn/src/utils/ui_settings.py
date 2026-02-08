import gradio as gr


class UISettings:
    @staticmethod
    def toggle_sidebar(state):
        state = not state
        return gr.update(visible=state), state

    @staticmethod
    def feedback(data: gr.LikeData):
        if data.liked:
            print(f"User liked response: {data.value}")
        else:
            print(f"User disliked response: {data.value}")
