# Q6
import torch
#x = torch.tensor([2.0], requires_grad=True)
#y = x**2 + 3 * x
#y.backward()
#print("x.grad =", x.grad)

#Q7 a

# x = torch.tensor([2.0], requires_grad=True)
# w = torch.tensor([1.0, 3.0])
# y = w[0] * x**2 + w[1] * x
# y.backward()
# print("x.grad =", x.grad)
# print("w.grad =", w.grad)


#Q7b

# x = torch.tensor([2.0], requires_grad=True)
# w = torch.tensor([1.0, 3.0], requires_grad=True)
# y = w[0] * x**2 + w[1] * x
# y.backward()
# print("x.grad =", x.grad)
# print("w.grad =", w.grad)



#Q8b:

# x = torch.tensor([1.0], requires_grad=True)
# y = x * 3
# w = y * 2        # use y directly instead of a detached copy
# w.backward()
# print(x.grad)    # tensor([6.])


# Q9
x = torch.tensor([1.0], requires_grad=True)
y1 = x * 2
y1.backward()
print("After first backward: x.grad =", x.grad)

y2 = x * 3
y2.backward()
print("After second backward: x.grad =", x.grad)