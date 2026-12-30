struct VertexOutput {
    float4 position : SV_Position;
    float3 color : COLOR0;
};

[shader("vertex")]
VertexOutput vertexMain(uint id : SV_VertexID) {
    // Three vertices in clip space, with no vertex buffer.
    static const float2 positions[3] = {
        float2( 0.00,  0.78),
        float2(-0.76, -0.54),
        float2( 0.76, -0.54)
    };
    static const float3 colors[3] = {
        float3(1.00, 0.18, 0.09),
        float3(0.04, 0.90, 0.55),
        float3(0.12, 0.26, 1.00)
    };

    VertexOutput v;
    v.position = float4(positions[id], 0.0, 1.0);
    v.color = colors[id];
    return v;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput v) : SV_Target0 {
    return float4(v.color, 1.0);
}
