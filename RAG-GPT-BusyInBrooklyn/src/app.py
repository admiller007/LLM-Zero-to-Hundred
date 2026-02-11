"""
Busy in Brooklyn RAG Chatbot - Gradio Web Application

A recipe Q&A chatbot powered by RAG over all content from busyinbrooklyn.com.
Based on the RAG-GPT architecture from LLM-Zero-to-Hundred.
"""

import gradio as gr
from utils.chatbot import ChatBot
from utils.ui_settings import UISettings


with gr.Blocks(
    title="Busy in Brooklyn - Recipe Chatbot",
    theme=gr.themes.Soft(primary_hue="orange", secondary_hue="amber"),
    css="""
    .chatbot-header { text-align: center; margin-bottom: 10px; }
    .chatbot-header h1 { color: #d4721a; }
    """,
) as demo:

    gr.Markdown(
        """
        # Busy in Brooklyn - Recipe Chatbot
        *Ask me anything about recipes from [Busy in Brooklyn](https://busyinbrooklyn.com)!*

        I can help you find recipes, suggest ingredients, explain cooking techniques,
        and more - all based on content from the blog.
        """,
        elem_classes="chatbot-header",
    )

    with gr.Tabs():
        with gr.TabItem("Chat"):
            # --- Row 1: Chatbot + Reference sidebar ---
            with gr.Row():
                with gr.Column(visible=False) as reference_bar:
                    ref_output = gr.Markdown(label="Recipe Sources")

                with gr.Column(scale=3) as chatbot_output:
                    chatbot = gr.Chatbot(
                        [],
                        elem_id="chatbot",
                        bubble_full_width=False,
                        height=500,
                        placeholder="Ask me about any recipe from Busy in Brooklyn!",
                    )
                    chatbot.like(UISettings.feedback, None, None)

            # --- Row 2: Input ---
            with gr.Row():
                input_txt = gr.Textbox(
                    lines=2,
                    scale=8,
                    placeholder='Try: "What\'s a good recipe for challah?" or "How do I make date bark?"',
                    container=False,
                    show_label=False,
                )

            # --- Row 3: Controls ---
            with gr.Row():
                submit_btn = gr.Button(value="Send", variant="primary")
                sidebar_state = gr.State(False)
                ref_btn = gr.Button(value="Show Sources")
                ref_btn.click(
                    UISettings.toggle_sidebar,
                    [sidebar_state],
                    [reference_bar, sidebar_state],
                )
                temperature_bar = gr.Slider(
                    minimum=0,
                    maximum=1,
                    value=0.3,
                    step=0.1,
                    label="Temperature",
                    info="Lower = more focused, Higher = more creative",
                )
                clear_btn = gr.ClearButton([input_txt, chatbot])

            # --- Event handlers ---
            input_txt.submit(
                fn=ChatBot.respond,
                inputs=[chatbot, input_txt, temperature_bar],
                outputs=[input_txt, chatbot, ref_output],
                queue=False,
            ).then(
                lambda: gr.Textbox(interactive=True), None, [input_txt], queue=False
            )

            submit_btn.click(
                fn=ChatBot.respond,
                inputs=[chatbot, input_txt, temperature_bar],
                outputs=[input_txt, chatbot, ref_output],
                queue=False,
            ).then(
                lambda: gr.Textbox(interactive=True), None, [input_txt], queue=False
            )

        # --- About Tab ---
        with gr.TabItem("About"):
            gr.Markdown(
                """
                ## About This Chatbot

                This is a **Retrieval Augmented Generation (RAG)** chatbot built on top of
                content from [Busy in Brooklyn](https://busyinbrooklyn.com), a food blog
                by Chanie that focuses on modernizing traditional food.

                ### How it works

                1. **Scraping**: All recipe pages from busyinbrooklyn.com are scraped
                   (respecting rate limits)
                2. **Chunking**: Content is split into manageable chunks using
                   RecursiveCharacterTextSplitter
                3. **Embedding**: Chunks are embedded locally using GPTasty/TastyRecipeEmbedder,
                   a recipe-specialized embedding model - no API key needed
                4. **Storage**: Embeddings are stored in a ChromaDB vector database
                5. **Retrieval**: When you ask a question, the most relevant chunks are
                   retrieved via similarity search
                6. **Generation**: DeepSeek synthesizes a helpful answer from the retrieved content

                ### Architecture

                Built using the **RAG-GPT** pattern from
                [LLM-Zero-to-Hundred](https://github.com/Farzad-R/LLM-Zero-to-Hundred),
                adapted for web content scraping with DeepSeek as the LLM.

                **Stack:** Python, LangChain, ChromaDB, DeepSeek, HuggingFace, Gradio, BeautifulSoup
                """
            )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
