#include "markers/%MARKER.glsl"
#include "utils.glsl"

varying vec4 v_color;
varying float v_size;
uniform vec2 u_zoom;

uniform float u_outline_width;
uniform float u_fill_alpha;
uniform float u_shade_alpha;
uniform float u_edge_width;
uniform float u_edge_alpha;

// Coverage of a pixel by the region where the signed distance is negative, over a 1 px border.
float coverage(float distance)
{
    return clamp(0.5 - distance, 0.0, 1.0);
}

void main()
{
    vec2 P = gl_PointCoord.xy - vec2(0.5, 0.5);
    float point_size = v_size + 5.;
    %MARKER_SCALING
    float distance = marker_%MARKER(P * point_size, marker_size);

    // From the outside to the inside: a dark edge, the outline, and the translucent fill, which
    // is drawn over a translucent dark shade.
    float marker = coverage(distance);
    float inside = coverage(distance + u_outline_width);
    float edge = (coverage(distance - u_edge_width) - marker) * u_edge_alpha;
    float shade = inside * (1.0 - u_fill_alpha) * u_shade_alpha;
    float colored = (marker - inside) + inside * u_fill_alpha;

    float alpha = edge + shade + colored;
    if (alpha <= 0.0) discard;
    // The edge and the shade are black: only the outline and the fill bring color.
    gl_FragColor = vec4(v_color.rgb * colored / alpha, v_color.a * alpha);
}
