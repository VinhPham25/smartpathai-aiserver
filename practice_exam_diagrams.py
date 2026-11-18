"""Bounded diagram data for practice exams; no executable markup or image URLs."""
from typing import Annotated, List, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DiagramData(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, str_strip_whitespace=True)


Label = Annotated[str, Field(min_length=1, max_length=80)]
Coordinate = Annotated[float, Field(ge=-1_000_000, le=1_000_000)]


class Point(DiagramData):
    x: Coordinate
    y: Coordinate


class PlotSeries(DiagramData):
    label: Label
    style: Literal['line', 'scatter']
    points: List[Point] = Field(min_length=1, max_length=200)


class PlotDiagram(DiagramData):
    kind: Literal['plot']
    caption: Label
    x_label: Label
    y_label: Label
    x_min: Coordinate
    x_max: Coordinate
    y_min: Coordinate
    y_max: Coordinate
    series: List[PlotSeries] = Field(min_length=1, max_length=6)

    @model_validator(mode='after')
    def validate_bounds(self):
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError('Plot axes must have increasing bounds')
        if any(not (self.x_min <= p.x <= self.x_max and self.y_min <= p.y <= self.y_max)
               for series in self.series for p in series.points):
            raise ValueError('Plot points must lie within the axes')
        return self


class DiagramNode(DiagramData):
    id: Annotated[str, Field(min_length=1, max_length=40)]
    label: Annotated[str, Field(min_length=1, max_length=40)]
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class DiagramEdge(DiagramData):
    source: Annotated[str, Field(min_length=1, max_length=40)]
    target: Annotated[str, Field(min_length=1, max_length=40)]
    label: str = Field(max_length=40)
    directed: bool


class NodeLinkDiagram(DiagramData):
    kind: Literal['node_link']
    caption: Label
    nodes: List[DiagramNode] = Field(min_length=2, max_length=20)
    edges: List[DiagramEdge] = Field(min_length=1, max_length=40)

    @model_validator(mode='after')
    def validate_edges(self):
        ids = {node.id for node in self.nodes}
        if len(ids) != len(self.nodes):
            raise ValueError('Diagram node IDs must be unique')
        if len({(node.x, node.y) for node in self.nodes}) != len(self.nodes):
            raise ValueError('Diagram nodes must have distinct positions')
        pairs = set()
        for edge in self.edges:
            if edge.source not in ids or edge.target not in ids:
                raise ValueError(f'Diagram edge {edge.source!r} -> {edge.target!r} references a missing node id')
            pair, reverse = (edge.source, edge.target), (edge.target, edge.source)
            if pair in pairs or (not edge.directed and reverse in pairs):
                raise ValueError('Duplicate edges in the same direction are not supported')
            pairs.add(pair)
            if not edge.directed:
                pairs.add(reverse)
        return self


# Plain union emits anyOf, supported by the model's strict structured-output API.
Diagram = Union[PlotDiagram, NodeLinkDiagram]
