#include "service/http_server.h"

#include <sstream>

namespace rlhfast {

HttpServer::HttpServer(int port) : port_(port) {}

std::string HttpServer::Describe() const {
    std::ostringstream out;
    out << "RLHFast service placeholder listening on port " << port_;
    return out.str();
}

}  // namespace rlhfast
