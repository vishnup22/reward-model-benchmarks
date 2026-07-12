#pragma once

#include <string>

namespace rlhfast {

class HttpServer {
public:
    explicit HttpServer(int port);
    std::string Describe() const;

private:
    int port_;
};

}  // namespace rlhfast
