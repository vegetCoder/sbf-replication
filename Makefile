CXXFLAGS = -O3 -std=c++17 -fPIC
all: forest.so prefix.so scan.so
%.so: %.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@
