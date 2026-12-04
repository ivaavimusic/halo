# MARC decision API as a Hugging Face Docker Space (the no-Modal path). Same API as marc/demo_modal.py.
# Build context: the Space repo, holding this Dockerfile, app.py and the three files from marc/demo/.
FROM public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
ENTRYPOINT []
WORKDIR /srv
COPY app.py ratelimit.py system_prompt.txt samples.json benchmarks.json /srv/
ENV HF_HOME=/tmp/hf
EXPOSE 7860
CMD ["python3", "-m", "uvicorn", "app:api", "--host", "0.0.0.0", "--port", "7860"]
