class Value:
    #children is a tuple of Value objects
    def __init__(self,data,_children=(),_op=''):
        self.data=data
        self.grad=0.0
        self._backward=lambda:None
        #this is to define the update the next nodes gradient or grad by using current node
        self._prev=set(_children) 
        self._op=_op
    #repr is used to print out the string when called or else u would see a object
    def __repr__(self):
        return f"Value(data={self.data})"
    #underscore methods to define operators these are not used as functions
    #this is for + operation 
    #internally a+b is a.__add__(b)
    def __add__(self,other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data+other.data,(self,other),'+')
        #closures property in python remembers self,other etc
        def _backward():
            self.grad +=1.0*out.grad #chain rule here 
            other.grad +=1.0*out.grad#same 
        out._backward=_backward
        
        return out
    def __mul__(self,other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data*other.data,(self,other),'*')
        def _backward():
            self.grad +=other.data*out.grad #chain rule here 
            other.grad +=self.data*out.grad#same 
        out._backward=_backward
        return out
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out
    
    def relu(self):
        out=Value(0 if self.data<0 else self.data,(self,),'ReLU')
        def _backward():
            self.grad+=(out.data>0)*out.grad 
            
        out._backward=_backward
        return out
    #topo sort
    def backward(self):
        topo=[]
        visited=set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad=1
        for v in reversed(topo):
            v._backward()
    
    def __neg__(self): # -self
        return self * -1

    def __radd__(self, other): # other + self
        return self + other

    def __sub__(self, other): # self - other
        return self + (-other)

    def __rsub__(self, other): # other - self
        return other + (-self)

    def __rmul__(self, other): # other * self
        return self * other

    def __truediv__(self, other): # self / other
        return self * other**-1

    def __rtruediv__(self, other): # other / self
        return other * self**-1

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"


