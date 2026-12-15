def backprop_graph(w1: float, w2: float, x: float) -> dict:
    """
    Returns the forward intermediates and leaf gradients.
    """

    p1 = w1*x
    p2 = w2*(x**2)
    sum_val = p2+p1

    dw1 = x if sum_val > 0 else 0
    dw2 = x**2 if sum_val > 0 else 0
    dx = w1 + 2*w2*x if sum_val > 0 else 0

    if sum_val > 0:
        fin = sum_val
    else:
        fin = 0

    output_dict = {"forward":{"output":fin ,"prod1":p1,"prod2":p2,"sum_val":sum_val,"x_sq":x**2},"gradients":{"d_w1":dw1,"d_w2":dw2,"d_x":dx}}
    return output_dict