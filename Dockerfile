FROM python:3.11-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
USER user
ENV HOST=0.0.0.0 PORT=7860 RESCAN=1 SOURCE=sg
EXPOSE 7860
CMD ["python", "-m", "streetsense.server", "7860", "6"]
