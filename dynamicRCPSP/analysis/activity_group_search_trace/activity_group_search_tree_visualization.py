import dash
from dash import dcc, html, callback, Input, Output, State
import json
import networkx as nx
from plotly import graph_objects as go


def build_graph(graphs, cur_decision_round):
    if graphs is None or cur_decision_round < 0 or cur_decision_round >= len(graphs):
        return go.Figure()
    # convert to networkx grpah
    G = nx.node_link_graph(graphs[cur_decision_round])
    # get the positions of the nodes using graphviz layout
    pos = nx.nx_pydot.graphviz_layout(G, prog="dot")

    for i, node in enumerate(G.nodes()):
        G.nodes[node]["pos"] = pos[node]

    # Create a figure of edges
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = G.nodes[edge[0]]["pos"]
        x1, y1 = G.nodes[edge[1]]["pos"]
        edge_x.append(x0)
        edge_x.append(x1)
        edge_x.append(None)
        edge_y.append(y0)
        edge_y.append(y1)
        edge_y.append(None)

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=0.5, color="#888"),
        hoverinfo="none",
        mode="lines",
    )

    # Create a figure of nodes
    node_x = []
    node_y = []
    node_symbol = []
    node_opacity = []
    for node in G.nodes():
        x, y = G.nodes[node]["pos"]
        node_x.append(x)
        node_y.append(y)
        node_symbol.append("star" if G.nodes[node]["final_decision"] else "circle")
        # linear opcality for node color based on node id
        node_opacity.append(0.3 + node / len(G.nodes()) * 0.7)

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hoverinfo="text",
        marker=dict(
            showscale=True,
            # colorscale options
            #'Greys' | 'YlGnBu' | 'Greens' | 'YlOrRd' | 'Bluered' | 'RdBu' |
            #'Reds' | 'Blues' | 'Picnic' | 'Rainbow' | 'Portland' | 'Jet' |
            #'Hot' | 'Blackbody' | 'Earth' | 'Electric' | 'Viridis' |
            colorscale="Hot",
            reversescale=True,
            color=[],
            size=10,
            symbol=node_symbol,
            opacity=node_opacity,
            colorbar=dict(
                thickness=15,
                # title=dict(text="Node ID", side="right"),
                title=dict(text="Priority value", side="right"),
                xanchor="left",
            ),
            line_width=2,
        ),
    )

    # Render the node colors and text
    node_adjacencies = []
    node_text = []
    # for node, adjacencies in enumerate(G.adjacency()):
    #     node_adjacencies.append(len(adjacencies[1]))
    #     node_text.append(f"{node}\nPriority: {G.nodes[node]['priority']}\nSelected: {G.nodes[node]['selected']}\nRemaining: {G.nodes[node]['remaining']}")
    for node in G.nodes(data=True):
        node_text.append(
            f"{node[0]}\nPriority: {node[1]['priority']}\nSelected: {node[1]['selected']}\nRemaining: {node[1]['remaining']}"
        )
        node_adjacencies.append(node[1]["priority"])
        # node_adjacencies.append(node[0])

    node_trace.marker.color = node_adjacencies
    node_trace.text = node_text

    # Create the figure
    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title=dict(text="<br>Network graph made with Python", font=dict(size=16)),
            showlegend=False,
            hovermode="closest",
            margin=dict(b=20, l=5, r=5, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        ),
    )

    return fig


# 初始化 Dash 应用
app = dash.Dash(__name__, prevent_initial_callbacks="initial_duplicate")

# 布局
app.layout = html.Div(
    [
        html.Div(
            [
                html.Div(
                    [
                        html.H2("菜单栏", style={"margin-bottom": "20px"}),
                        dcc.Upload(
                            id="upload-data",
                            children=html.Div(
                                ["Drag and Drop or ", html.A("Select Files")]
                            ),
                            style={
                                "width": "100%",
                                "height": "60px",
                                "lineHeight": "60px",
                                "borderWidth": "1px",
                                "borderStyle": "dashed",
                                "borderRadius": "5px",
                                "textAlign": "center",
                                "margin": "10px",
                            },
                        ),
                        html.P(
                            "当前决策轮次: {}".format(0),
                            id="current-round-text",
                        ),
                        html.Button("Previous", id="btn-prev", n_clicks=0),
                        html.Button("Next", id="btn-next", n_clicks=0),
                        dcc.Dropdown(
                            id="dropdown",
                            options=[
                                {"label": "选项 1", "value": "option1"},
                                {"label": "选项 2", "value": "option2"},
                                {"label": "选项 3", "value": "option3"},
                            ],
                            value="option1",  # 默认选项
                            style={"margin-top": "10px"},
                        ),
                    ],
                    style={
                        "width": "20%",
                        "background-color": "#f4f4f4",
                        "padding": "20px",
                        "display": "flex",
                        "flex-direction": "column",
                        "gap": "10px",
                    },
                ),
                html.Div(
                    [dcc.Graph(figure=None, id="main-graph")],
                    style={"flex": "1", "padding": "20px"},
                ),
            ],
            style={"display": "flex", "height": "100vh"},
        ),
        html.Div(
            [
                html.H2("底部slider", style={"margin-bottom": "20px"}),
                dcc.Slider(
                    id="bottom-slider",
                    min=0,
                    max=0,
                    step=1,
                    value=0,
                    marks={i: str(i) for i in range(0, 0, 5)},
                    tooltip={"placement": "bottom", "always_visible": True},
                ),
            ]
        ),
        dcc.Store(id="graphs_data", data=None),
        dcc.Store(id="cur_decision_round", data=0),
        dcc.Store(id="min_decision_round", data=0),
        dcc.Store(id="max_decision_round", data=0),
    ],
)


# 文件上传后，更新slider，graph
@app.callback(
    Output("graphs_data", "data"),
    Output("main-graph", "figure", allow_duplicate=True),
    Output("cur_decision_round", "data", allow_duplicate=True),
    Output("max_decision_round", "data"),
    Output("bottom-slider", "max"),
    Output("bottom-slider", "value", allow_duplicate=True),
    Output("bottom-slider", "marks"),
    Input("upload-data", "filename"),
    Input("upload-data", "contents"),
)
def upload_file(filename, contents):
    if contents is None:
        return None, go.Figure(), 0, 0, 0, 0, {}
    # 处理上传的文件内容
    import base64

    base64_data = contents.split(",")[1]
    decoded_data = base64.b64decode(base64_data)
    # 假设上传的文件是 JSON 格式
    try:
        graph_data = json.loads(decoded_data)
        return (
            graph_data,
            build_graph(graph_data, 0),
            0,
            len(graph_data) - 1,
            len(graph_data) - 1,
            0,
            {i: str(i) for i in range(len(graph_data))},
        )
    except Exception as e:
        print(f"Error decoding JSON: {e}")
        return


# 点击按钮后，更新当前决策轮次和slider的值
@app.callback(
    Output("cur_decision_round", "data", allow_duplicate=True),
    Output("bottom-slider", "value"),
    Input(component_id="btn-prev", component_property="n_clicks"),
    Input(component_id="btn-next", component_property="n_clicks"),
    State("cur_decision_round", "data"),
    State("min_decision_round", "data"),
    State("max_decision_round", "data"),
)
def update_decision_round(
    btn_prev, btn_next, cur_decision_round, min_decision_round, max_decision_round
):
    changed_id = dash.callback_context.triggered_id
    if changed_id == "btn-prev" and cur_decision_round > 0:
        cur_decision_round = max(min_decision_round, cur_decision_round - 1)
    elif changed_id == "btn-next" and cur_decision_round < max_decision_round:
        cur_decision_round = min(max_decision_round, cur_decision_round + 1)
    return cur_decision_round, cur_decision_round


# 通过slider更新当前决策轮次
@app.callback(
    Output("cur_decision_round", "data"),
    Input("bottom-slider", "value"),
)
def update_decision_round_by_slider(slider_value):
    return slider_value


# 当当前决策轮次变化时，更新图表和显示的轮次信息
@app.callback(
    Output("current-round-text", "children", allow_duplicate=True),
    Output("main-graph", "figure"),
    State("graphs_data", "data"),
    Input("cur_decision_round", "data"),
)
def update_current_round(graphs, cur_decision_round):
    return "当前决策轮次: {}".format(cur_decision_round), build_graph(
        graphs, cur_decision_round
    )


app.run(debug=True)
