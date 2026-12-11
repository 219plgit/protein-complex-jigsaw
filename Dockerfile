# A container with the exact engine, the command line and the test suite.
#   docker build -t pcjigsaw .
#   docker run --rm pcjigsaw pcjigsaw-analyse examples/analyse/eif3_interactions.csv --nucleus Prt1 --bottlenecks
#   docker run --rm pcjigsaw pytest -q
# The neural GFlowNets need PyTorch and are not installed here; add ".[dev,gfn]" below for them.
FROM python:3.12-slim
WORKDIR /pcj
COPY . /pcj
RUN python -m pip install --no-cache-dir -e ".[dev]"
CMD ["pcjigsaw-analyse", "examples/analyse/eif3_interactions.csv", "--nucleus", "Prt1", "--bottlenecks"]
