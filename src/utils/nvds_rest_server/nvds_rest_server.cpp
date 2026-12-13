/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <atomic>
#include "nvds_rest_server.h"
#include "nvds_parse.h"
#include <iostream>
#include <unistd.h>
#include <memory>
#include "CivetServer.h"
#include "prometheus_client.h"
#include "prometheus/text_serializer.h"
#include <sstream>
#include "opentelemetry_client.h"

#define stringify( name ) #name

/* ---------------------------------------------------------------------------
**  http callback
** -------------------------------------------------------------------------*/
class NvDsRestServer:public CivetServer
{
public:
  typedef std::function < NvDsServerStatusCode (const Json::Value &,
      const Json::Value &, Json::Value &,
      struct mg_connection *conn) > httpFunction;

    NvDsRestServer (const std::vector < std::string > &options);

  void addRequestHandler (std::map < std::string, httpFunction > &func);
  std::map < std::string, void *> requestList;
};

std::pair < int,
    std::string >
NvDsServerStatusCodeToHttpStatusCode (NvDsServerStatusCode code);

bool iequals (const std::string & a, const std::string & b);

int log_message (const struct mg_connection *conn, const char *message);

const struct CivetCallbacks *getCivetCallbacks ();

static bool log_api_info (const std::string & api_name);

NvDsServerStatusCode VersionInfo (Json::Value & response, struct mg_connection *conn);

NvDsServerStatusCode
handleCustomReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < NvDsServerStatusCode (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn, void *ctx) > custom_cb);

NvDsServerStatusCode
handleUpdateROI (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerRoiInfo * roi_ctx, void *ctx) > roi_cb,
    std::string uri);

NvDsServerStatusCode
handleOsdReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerOsdInfo * osd_ctx, void *ctx) > osd_cb,
    std::string uri);

NvDsServerStatusCode
handleEncReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerEncInfo * enc_ctx, void *ctx) > enc_cb,
    std::string uri);

NvDsServerStatusCode
handleConvReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerConvInfo * conv_ctx, void *ctx) > conv_cb,
    std::string uri);

NvDsServerStatusCode
handleMuxReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerMuxInfo * mux_ctx, void *ctx) > mux_cb,
    std::string uri);

NvDsServerStatusCode
handleAppReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerAppInstanceInfo * appinstance_ctx,
        void *ctx) > appinstance_cb, std::string uri);

NvDsServerStatusCode
handleDecReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerDecInfo * dec_ctx, void *ctx) > dec_cb,
    std::string uri);

NvDsServerStatusCode
handleAddStream (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerStreamInfo * stream_ctx, void *ctx) > stream_cb,
    std::string uri);

NvDsServerStatusCode
handleRemoveStream (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerStreamInfo * stream_ctx, void *ctx) > stream_cb,
    std::string uri);

NvDsServerStatusCode
handleModelLoad (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerModelInfo * model_ctx, void *ctx) > model_cb,
    std::string uri);

NvDsServerStatusCode
handleModelUnload (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerModelInfo * model_ctx, void *ctx) > model_cb,
    std::string uri);

NvDsServerStatusCode
handleModelUpdate (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerModelInfo * model_ctx, void *ctx) > model_cb,
    std::string uri);

/* model/routing serves BOTH verbs on one uri, so it needs both callbacks:
 * route_cb for the POST (write) and get_request_cb for the GET (snapshot). */
NvDsServerStatusCode
handleModelRouting (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerRouteInfo * route_ctx, void *ctx) > route_cb,
    std::function < void (NvDsServerGetRequestInfo * get_request_ctx, void *ctx) > get_request_cb,
    std::string uri);

NvDsServerStatusCode
handleGetRequest (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerGetRequestInfo * get_request_ctx, void *ctx) > get_request_cb,
    std::string uri);

NvDsServerStatusCode
handleInferReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerInferInfo * infer_ctx, void *ctx) > infer_cb,
    std::string uri);

NvDsServerStatusCode
handleNvTrackerReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerNvTrackerInfo * nvtrack_ctx, void *ctx) > nvtrack_cb,
    std::string uri);

NvDsServerStatusCode
handleInferServerReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerInferServerInfo * inferserver_ctx,
        void *ctx) > inferserver_cb, std::string uri);

NvDsServerStatusCode
handleUpdateAnalytics (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerAnalyticsInfo * analytics_ctx, void *ctx) > analytics_cb,
    std::string uri);

NvDsServerStatusCode
handleTextEmbeddingReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerTextEmbeddingInfo * text_embedding_ctx, void *ctx) > text_embedding_cb,
    std::string uri);

NvDsServerStatusCode
handleImageEmbeddingReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerImageEmbeddingInfo * image_embedding_ctx, void *ctx) > image_embedding_cb,
    std::string uri);

std::pair < int,
    std::string >
NvDsServerStatusCodeToHttpStatusCode (NvDsServerStatusCode code)
{
  switch ((int) code) {
    case StatusOk:
      return std::make_pair (200, "OK");
    case StatusAccepted:
      return std::make_pair (202, "Accepted");
    case StatusBadRequest:
      return std::make_pair (400, "Bad Request");
    case StatusNotFound:
      return std::make_pair (404, "Not Found");
    case StatusConflict:
      return std::make_pair (409, "Conflict");
    case StatusUnauthorized:
      return std::make_pair (401, "Unauthorized");
    case StatusForbidden:
      return std::make_pair (403, "Forbidden");
    case StatusMethodNotAllowed:
      return std::make_pair (405, "Method Not Allowed");
    case StatusNotAcceptable:
      return std::make_pair (406, "Not Acceptable");
    case StatusProxyAuthenticationRequired:
      return std::make_pair (407, "Proxy Authentication Required");
    case StatusRequestTimeout:
      return std::make_pair (408, "Request Timout");
    case StatusPreconditionFailed:
      return std::make_pair (412, "Precondition Failed");
    case StatusPayloadTooLarge:
      return std::make_pair (413, "Payload Too Large");
    case StatusUriTooLong:
      return std::make_pair (414, "Uri Too Long");
    case StatusUnsupportedMediaType:
      return std::make_pair (415, "Unsupported Media Type");
    case StatusInternalServerError:
      return std::make_pair (500, "Internal Server Error");
    case StatusNotImplemented:
      return std::make_pair (501, "Not Implemented");
    case StatusServiceUnavailable:
      return std::make_pair (503, "Service Unavailable");
    default:
      return std::make_pair (501, "Not Implemented");
  }
}

/* Reverse of the table above, so the enum <-> HTTP correspondence is defined
 * once. Unrecognised codes map to StatusBadRequest. */
NvDsServerStatusCode
NvDsServerHttpStatusCodeToStatusCode (int http_code)
{
  for (int c = StatusOk; c <= StatusConflict; ++c) {   /* StatusConflict is last */
    NvDsServerStatusCode code = (NvDsServerStatusCode) c;
    if (NvDsServerStatusCodeToHttpStatusCode (code).first == http_code)
      return code;
  }
  return StatusBadRequest;
}

bool
iequals (const std::string & a, const std::string & b)
{
  return std::equal (a.begin (), a.end (),
      b.begin (), b.end (),[](char str1, char str2) {
        return std::tolower (str1) == std::tolower (str2);
      }
  );
}


int
log_message (const struct mg_connection *conn, const char *message)
{
  fprintf (stderr, "%s\n", message);
  // LOG(verbose) << "HTTP SERVER: " << message << endl;
  return 0;
}

static struct CivetCallbacks _callbacks;
const struct CivetCallbacks *
getCivetCallbacks ()
{
  //memset(&_callbacks, 0, sizeof(_callbacks));
  _callbacks.log_message = &log_message;
  return &_callbacks;
}

static bool
log_api_info (const std::string & api_name)
{
  if ((api_name == "/api/stream/status") || (api_name == "/api/stream/stats")) {
    return false;
  }
  return true;
}

/* ---------------------------------------------------------------------------
**  Civet HTTP callback
** -------------------------------------------------------------------------*/
class RequestHandler:public CivetHandler
{
public:
  RequestHandler (std::string uri,
      NvDsRestServer::httpFunction & func):m_uri (std::move (uri))
  , m_func (func)
  {
  }

  bool handle (CivetServer * server, struct mg_connection *conn)
  {
    bool ret = false;
    Json::Value response;
    Json::Value req;
    NvDsServerStatusCode result;
    const struct mg_request_info *req_info = mg_get_request_info (conn);
    if (req_info == NULL) {
      std::cout << "req_info is NULL " << std::endl;
      return ret;
    }

    if (log_api_info (req_info->request_uri)) {
      std::cout << "uri:" << req_info->request_uri << std::endl;
      std::cout << "method:" << req_info->request_method << std::endl;
    }

    if (m_uri.back () != '*') {
      if (m_uri != req_info->request_uri) {
        std::cout << "Wrong API uri:" << req_info->request_uri <<
            " Please use correct uri: " << m_uri << std::endl;
        return ret;
      }
    }
    // read input
    Json::Value in;
    result = this->getInputMessage (req_info, conn, in);
    req["url"] = req_info->request_uri;
    req["method"] = req_info->request_method;
    req["query"] =
        req_info->query_string != NULL ? req_info->query_string : "";
    req["remote_addr"] = req_info->remote_addr;
    req["remote_user"] =
        req_info->remote_user != NULL ? req_info->remote_user : "";
    // Invoke API; catch exceptions so they never escape CivetWeb's C callback.
    try {
      result = m_func (req, in, response, conn);
    } catch (const std::exception & e) {
      std::cout << "REST handler exception: " << e.what () << std::endl;
      response["status"] = "HTTP/1.1 400 Bad Request";
      response["reason"] = std::string ("Invalid JSON request: ") + e.what ();
      result = NvDsServerStatusCode::StatusBadRequest;
    } catch (...) {
      std::cout << "REST handler exception: unknown exception" << std::endl;
      response["status"] = "HTTP/1.1 400 Bad Request";
      response["reason"] = "Invalid JSON request";
      result = NvDsServerStatusCode::StatusBadRequest;
    }

    return httpResponseHandler (result, response, conn);
  }

  bool httpResponseHandler (NvDsServerStatusCode & result, Json::Value & response,
      struct mg_connection *conn)
  {
    if (result == NvDsServerStatusCode::StatusOk) {
      mg_printf (conn, "HTTP/1.1 200 OK\r\n");
    } else {
      std::pair < int, std::string > http_err_code =
          NvDsServerStatusCodeToHttpStatusCode (result);
      std::string response =
          std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;
      mg_printf (conn, "%s\r\n", response.c_str ());
    }
    mg_printf (conn, "Access-Control-Allow-Origin: *\r\n");
    std::string content_type;
    if (response.isObject ()) {
      content_type = response.get ("content_type", "").asString ();
    }
    std::string answer;
    if (content_type.empty () == false) {
      answer = response.get ("data", "").asString ();
      if(content_type == "text/plain; version=0.0.4; charset=utf-8") {
        mg_printf (conn, "Content-Type: %s\r\n", content_type.c_str ());
      } else {
      mg_printf (conn, "Content-Type: image/jpeg\r\n");
      }
    } else {
      std::string ans (Json::writeString (m_writerBuilder, response));
      answer = std::move (ans);
      mg_printf (conn, "Content-Type: text/plain\r\n");
    }
    mg_printf (conn, "Content-Length: %zd\r\n", answer.size ());
    mg_printf (conn, "Connection: close\r\n");
    mg_printf (conn, "\r\n");
    mg_write (conn, answer.c_str (), answer.size ());
    return true;
  }

  bool handleGet (CivetServer * server, struct mg_connection *conn)
  {
    return handle (server, conn);
  }
  bool handlePost (CivetServer * server, struct mg_connection *conn)
  {
    return handle (server, conn);
  }
  bool handlePut (CivetServer * server, struct mg_connection *conn)
  {
    return handle (server, conn);
  }
  bool handleDelete (CivetServer * server, struct mg_connection *conn)
  {
    return handle (server, conn);
  }

private:
  std::string m_uri;
  NvDsRestServer::httpFunction m_func;
  Json::StreamWriterBuilder m_writerBuilder;
  Json::CharReaderBuilder m_readerBuilder;

  NvDsServerStatusCode getInputMessage (const struct mg_request_info *req_info,
      struct mg_connection *conn, Json::Value & out)
  {
    //Return if content length is zero otherwise procede to check content type
    if (req_info == NULL || conn == NULL) {
      out = Json::nullValue;
      std::string error_message = "Request Information is null";
      std::cout << error_message << std::endl;

      return NvDsServerStatusCode::StatusBadRequest;
    }
    long long tlen = req_info->content_length;
    if (tlen > 0) {
      std::string body;
      unsigned long long rlen;
      long long nlen = 0;
      char buf[1024] = "";
      while (nlen < tlen) {
        rlen = tlen - nlen;
        if (rlen > sizeof (buf)) {
          rlen = sizeof (buf);
        }
        rlen = mg_read (conn, buf, (size_t) rlen);
        if (rlen <= 0) {
          break;
        }
        try {
          body.append (buf, rlen);
        }
        catch (const std::exception & e)
        {
          std::cout << "Exception while fetching content data" << std::endl;
          break;
        }
        nlen += rlen;
      }
      // parse in
      std::unique_ptr < Json::CharReader >
          reader (m_readerBuilder.newCharReader ());
      std::string errors;
      if (!reader->parse (body.c_str (), body.c_str () + body.size (), &out,
              &errors)) {
        out = Json::nullValue;
        std::string error_message =
            std::string ("Received unknown message:") + body +
            std::string (" errors:") + errors;
        std::cout << error_message << std::endl;
        return NvDsServerStatusCode::StatusBadRequest;
      }
    }
    return NvDsServerStatusCode::StatusOk;
  }
};

/* ---------------------------------------------------------------------------
**  Constructor
** -------------------------------------------------------------------------*/
NvDsRestServer::NvDsRestServer (const std::vector < std::string > &options)
    :
CivetServer (options, getCivetCallbacks ())
{
  std::cout << "Civetweb version: v" << mg_version () << std::endl;
}

NvDsServerStatusCode
VersionInfo (Json::Value & response, struct mg_connection *conn)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  response["version"] = "DeepStream-SDK " "9.3" " - REST API Version v1";
  return ret;
}

void __attribute__((constructor)) nvds_rest_server_init (void);
void __attribute__((destructor)) nvds_rest_server_deinit (void);

void __attribute__((constructor)) nvds_rest_server_init (void)
{
  mg_init_library (0);
}

void __attribute__((destructor)) nvds_rest_server_deinit (void)
{
  mg_exit_library ();
}

void
nvds_rest_server_stop (NvDsRestServer * handler)
{
  std::cout << "Stopping the server..!! \n";

  auto otel_client = GET_OPENTELEMETRY(-1,"",true);
  if (otel_client && otel_client->isEnabled()) {
    std::cout << "Shutting down OpenTelemetry client...\n";
    otel_client->shutdown();
  }
  if (handler) {
    delete handler;
  }

  std::cout << "Stopped the server..!! \n";

}

NvDsServerStatusCode
handleUpdateAnalytics (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerAnalyticsInfo * analytics_ctx, void *ctx) > analytics_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {

    NvDsServerAnalyticsInfo analytics_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    analytics_info.uri = uri;

    void *custom_ctx = NULL;

    if (request_api.find ("reload-config") != std::string::npos) {
      analytics_info.analytics_flag = RELOAD_CONFIG;
    }
    if (nvds_rest_analytics_parse (in, &analytics_info) && (analytics_cb)) {
      analytics_cb (&analytics_info, &custom_ctx);
      switch (analytics_info.analytics_flag) {
        case RELOAD_CONFIG:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(analytics_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(analytics_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;

    res_info.reason = analytics_info.analytics_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = analytics_info.err_info.code;

  }
  return ret;
}

NvDsServerStatusCode
handleTextEmbeddingReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerTextEmbeddingInfo * text_embedding_ctx, void *ctx) > text_embedding_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "post")) {
    NvDsServerTextEmbeddingInfo text_embedding_info = { };
    text_embedding_info.uri = uri;
    text_embedding_info.text_embedding_flag = TEXT_EMBEDDING_GENERATE;

    void *custom_ctx = NULL;

    // Parse input JSON
    if (in.isMember("text_input") && in.isMember("model")) {
      text_embedding_info.text_input = in["text_input"].asString();
      text_embedding_info.model = in["model"].asString();

      if (text_embedding_cb) {
        text_embedding_cb (&text_embedding_info, &custom_ctx);

        if (text_embedding_info.status == TEXT_EMBEDDING_GENERATE_SUCCESS) {
          // Success response
          response["id"] = text_embedding_info.id;
          response["created"] = Json::Value::Int64(text_embedding_info.created);
          response["model"] = text_embedding_info.model;
          response["data"] = text_embedding_info.data;
        } else {
          // Error response
          response["code"] = "ErrorCode";
          response["message"] = text_embedding_info.text_embedding_log;
          ret = text_embedding_info.err_info.code;
        }
      }
    } else {
      // Missing required fields
      response["code"] = "BadRequest";
      response["message"] = "Missing required fields: text_input and model";
      ret = NvDsServerStatusCode::StatusBadRequest;
    }
  }

  return ret;
}

NvDsServerStatusCode
handleImageEmbeddingReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerImageEmbeddingInfo * image_embedding_ctx, void *ctx) > image_embedding_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "post")) {
    NvDsServerImageEmbeddingInfo image_embedding_info = { };
    image_embedding_info.uri = uri;
    image_embedding_info.image_embedding_flag = IMAGE_EMBEDDING_GENERATE;

    void *custom_ctx = NULL;

    if (in.isMember("image_path") && in.isMember("model")) {
      image_embedding_info.image_path = in["image_path"].asString();
      image_embedding_info.model = in["model"].asString();

      if (in.isMember("bbox") && in["bbox"].isObject()) {
        const Json::Value & bbox = in["bbox"];
        image_embedding_info.has_bbox = TRUE;
        image_embedding_info.bbox_left = bbox.get("left", 0.0).asDouble();
        image_embedding_info.bbox_top = bbox.get("top", 0.0).asDouble();
        image_embedding_info.bbox_width = bbox.get("width", 0.0).asDouble();
        image_embedding_info.bbox_height = bbox.get("height", 0.0).asDouble();
      } else {
        image_embedding_info.has_bbox = FALSE;
      }

      if (image_embedding_cb) {
        image_embedding_cb (&image_embedding_info, &custom_ctx);

        if (image_embedding_info.status == IMAGE_EMBEDDING_GENERATE_SUCCESS) {
          response["id"] = image_embedding_info.id;
          response["created"] = Json::Value::Int64(image_embedding_info.created);
          response["model"] = image_embedding_info.model;
          response["data"] = image_embedding_info.data;
        } else {
          response["code"] = "ErrorCode";
          response["message"] = image_embedding_info.image_embedding_log;
          ret = image_embedding_info.err_info.code;
        }
      }
    } else {
      response["code"] = "BadRequest";
      response["message"] = "Missing required fields: image_path and model";
      ret = NvDsServerStatusCode::StatusBadRequest;
    }
  }

  return ret;
}

NvDsServerStatusCode
handleInferReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerInferInfo * infer_ctx, void *ctx) > infer_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {
    NvDsServerInferInfo infer_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    infer_info.uri = uri;

    void *custom_ctx = NULL;

    if (request_api.find ("set-interval") != std::string::npos) {
      infer_info.infer_flag = INFER_INTERVAL;
    }
    if (nvds_rest_infer_parse (in, &infer_info) && (infer_cb)) {
      infer_cb (&infer_info, &custom_ctx);

      switch (infer_info.infer_flag) {
        case INFER_INTERVAL:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(infer_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(infer_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;

    res_info.reason = infer_info.infer_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = infer_info.err_info.code;
  }

  return ret;
}


NvDsServerStatusCode
handleNvTrackerReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerNvTrackerInfo * nvtrack_ctx, void *ctx) > nvTracker_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {
    NvDsServerNvTrackerInfo nvtracker_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    nvtracker_info.uri = uri;

    void *custom_ctx = NULL;

    if (request_api.find ("config-path") != std::string::npos) 
    {
      nvtracker_info.nvTracker_flag = NVTRACKER_CONFIG;
      nvtracker_info.config_path = "NO_PATH_SET";
    }
    if (nvds_rest_nvtracker_parse(in, &nvtracker_info) && (nvTracker_cb)) {
      nvTracker_cb(&nvtracker_info, &custom_ctx);

      switch (nvtracker_info.nvTracker_flag) {
        case NVTRACKER_CONFIG:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(nvtracker_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(nvtracker_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;

    res_info.reason = nvtracker_info.nvTracker_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = nvtracker_info.err_info.code;
  }

  return ret;
}

NvDsServerStatusCode
handleInferServerReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerInferServerInfo * inferserver_ctx,
        void *ctx) > inferserver_cb, std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {
    NvDsServerInferServerInfo inferserver_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    inferserver_info.uri = uri;

    void *custom_ctx = NULL;
    if (request_api.find ("set-interval") != std::string::npos) {
      inferserver_info.inferserver_flag = INFERSERVER_INTERVAL;
    }

    if (nvds_rest_inferserver_parse (in, &inferserver_info) && (inferserver_cb)) {
      inferserver_cb (&inferserver_info, &custom_ctx);
      switch (inferserver_info.inferserver_flag) {
        case INFERSERVER_INTERVAL:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(inferserver_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(inferserver_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;

    res_info.reason = inferserver_info.inferserver_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = inferserver_info.err_info.code;
  }

  return ret;
}

NvDsServerStatusCode
handleDecReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerDecInfo * dec_ctx, void *ctx) > dec_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {
    NvDsServerDecInfo dec_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    dec_info.uri = uri;

    void *custom_ctx = NULL;
    if (request_api.find ("drop-frame-interval") != std::string::npos) {
      dec_info.dec_flag = DROP_FRAME_INTERVAL;
    }
    if (request_api.find ("skip-frames") != std::string::npos) {
      dec_info.dec_flag = SKIP_FRAMES;
    }
    if (request_api.find ("low-latency-mode") != std::string::npos) {
      dec_info.dec_flag = LOW_LATENCY_MODE;
    }

    if (nvds_rest_dec_parse (in, &dec_info) && (dec_cb)) {
      dec_cb (&dec_info, &custom_ctx);
      switch (dec_info.dec_flag) {
        case DROP_FRAME_INTERVAL:
        case SKIP_FRAMES:
        case LOW_LATENCY_MODE:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(dec_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(dec_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;

    res_info.reason = dec_info.dec_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = dec_info.err_info.code;
  }

  return ret;
}

NvDsServerStatusCode
handleEncReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerEncInfo * enc_ctx, void *ctx) > enc_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {
    NvDsServerEncInfo enc_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    enc_info.uri = uri;

    void *custom_ctx = NULL;
    if (request_api.find ("bitrate") != std::string::npos) {
      enc_info.enc_flag = BITRATE;
    }
    if (request_api.find ("force-idr") != std::string::npos) {
      enc_info.enc_flag = FORCE_IDR;
    }
    if (request_api.find ("force-intra") != std::string::npos) {
      enc_info.enc_flag = FORCE_INTRA;
    }
    if (request_api.find ("iframe-interval") != std::string::npos) {
      enc_info.enc_flag = IFRAME_INTERVAL;
    }
    if (nvds_rest_enc_parse (in, &enc_info) && (enc_cb)) {
      enc_cb (&enc_info, &custom_ctx);
      switch (enc_info.enc_flag) {
        case BITRATE:
        case FORCE_IDR:
        case FORCE_INTRA:
        case IFRAME_INTERVAL:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(enc_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(enc_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
      " " + http_err_code.second;

    res_info.reason = enc_info.enc_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = enc_info.err_info.code;
  }

  return ret;
}

NvDsServerStatusCode
handleConvReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerConvInfo * conv_ctx, void *ctx) > conv_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {
    NvDsServerConvInfo conv_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    conv_info.uri = uri;

    void *custom_ctx = NULL;
    if (request_api.find ("srccrop") != std::string::npos) {
      conv_info.conv_flag = SRC_CROP;
    }
    if (request_api.find ("destcrop") != std::string::npos) {
      conv_info.conv_flag = DEST_CROP;
    }
    if (request_api.find ("flip-method") != std::string::npos) {
      conv_info.conv_flag = FLIP_METHOD;
    }
    if (request_api.find ("interpolation-method") != std::string::npos) {
      conv_info.conv_flag = INTERPOLATION_METHOD;
    }
    if (nvds_rest_conv_parse (in, &conv_info) && (conv_cb)) {
      conv_cb (&conv_info, &custom_ctx);
      switch (conv_info.conv_flag) {
        case SRC_CROP:
        case DEST_CROP:
        case FLIP_METHOD:
        case INTERPOLATION_METHOD:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(conv_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(conv_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;

    res_info.reason = conv_info.conv_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = conv_info.err_info.code;
  }

  return ret;
}

NvDsServerStatusCode
handleMuxReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerMuxInfo * mux_ctx, void *ctx) > mux_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {
    NvDsServerMuxInfo mux_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    mux_info.uri = uri;

    if (request_api.find ("batched-push-timeout") != std::string::npos) {
      mux_info.mux_flag = BATCHED_PUSH_TIMEOUT;
    }
    if (request_api.find ("max-latency") != std::string::npos) {
      mux_info.mux_flag = MAX_LATENCY;
    }

    void *custom_ctx = NULL;
    if (nvds_rest_mux_parse (in, &mux_info) && (mux_cb)) {
      mux_cb (&mux_info, &custom_ctx);
      switch (mux_info.mux_flag) {
        case BATCHED_PUSH_TIMEOUT:
        case MAX_LATENCY:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(mux_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(mux_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
    " " + http_err_code.second;

    res_info.reason = mux_info.mux_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = mux_info.err_info.code;
  }

  return ret;
}

NvDsServerStatusCode
handleOsdReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerOsdInfo * osd_ctx, void *ctx) > osd_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {
    NvDsServerOsdInfo osd_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    osd_info.uri = uri;

    if (request_api.find ("process-mode") != std::string::npos) {
      osd_info.osd_flag = PROCESS_MODE;
    }

    void *custom_ctx = NULL;
    if (nvds_rest_osd_parse (in, &osd_info) && (osd_cb)) {
      osd_cb (&osd_info, &custom_ctx);
      switch (osd_info.osd_flag) {
        case PROCESS_MODE:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(osd_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(osd_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
      " " + http_err_code.second;

    res_info.reason = osd_info.osd_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = osd_info.err_info.code;
  }
  return ret;
}

NvDsServerStatusCode
handleAppReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerAppInstanceInfo * appinstance_ctx,
        void *ctx) > appinstance_cb, std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {
    NvDsServerAppInstanceInfo appinstance_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    appinstance_info.uri = uri;

    if (request_api.find ("quit") != std::string::npos) {
      appinstance_info.appinstance_flag = QUIT_APP;
    }

    void *custom_ctx = NULL;
    if (nvds_rest_app_instance_parse (in, &appinstance_info)
        && (appinstance_cb)) {
      appinstance_cb (&appinstance_info, &custom_ctx);

      switch (appinstance_info.appinstance_flag) {
        case QUIT_APP:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(appinstance_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(appinstance_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;

    res_info.reason = appinstance_info.app_log;
    if (res_info.reason == "")
      res_info.reason = "NA";

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = appinstance_info.err_info.code;
  }

  return ret;
}

NvDsServerStatusCode
handleUpdateROI (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerRoiInfo * roi_ctx, void *ctx) > roi_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {

    NvDsServerRoiInfo roi_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    roi_info.uri = uri;

    void *custom_ctx = NULL;

    if (request_api.find ("update") != std::string::npos) {
      roi_info.roi_flag = ROI_UPDATE;
    }
    if (nvds_rest_roi_parse (in, &roi_info) && (roi_cb)) {
      roi_cb (&roi_info, &custom_ctx);
      switch (roi_info.roi_flag) {
        case ROI_UPDATE:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(roi_info.err_info.code);
          break;
        default:
          break;
      }
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(roi_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;

    res_info.reason = roi_info.roi_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    ret = roi_info.err_info.code;

  }
  return ret;
}

NvDsServerStatusCode
handleAddStream (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerStreamInfo * stream_ctx, void *ctx) > stream_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {

    NvDsServerStreamInfo stream_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    stream_info.uri = uri;

    void *custom_ctx = NULL;

    if (nvds_rest_stream_parse (in, &stream_info) && (stream_cb)) {
      stream_cb (&stream_info, &custom_ctx);
        http_err_code = NvDsServerStatusCodeToHttpStatusCode(stream_info.err_info.code);
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(stream_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;
    res_info.reason = stream_info.stream_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    /* Propagate callback/parse status so httpResponseHandler emits the real
     * HTTP code (previously always returned StatusOk → HTTP 200). */
    ret = stream_info.err_info.code;
  }
  return ret;
}

NvDsServerStatusCode
handleCustomReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < NvDsServerStatusCode (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn, void *ctx) > custom_cb)
{
  NvDsServerStatusCode ret =  NvDsServerStatusCode::StatusOk;
  void *custom_ctx;
  ret = custom_cb(req_info, in, response, conn, &custom_ctx);
  return ret;
}

NvDsServerStatusCode
handleRemoveStream (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerStreamInfo * stream_ctx, void *ctx) > stream_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {

  }

  if (iequals (request_method, "post")) {

    NvDsServerStreamInfo stream_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    stream_info.uri = uri;

    void *custom_ctx = NULL;

    if (nvds_rest_stream_parse (in, &stream_info) && (stream_cb)) {
      stream_cb (&stream_info, &custom_ctx);
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(stream_info.err_info.code);
    } else {
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(stream_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;
    res_info.reason = stream_info.stream_log;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;
    /* Propagate callback/parse status so httpResponseHandler emits the real
     * HTTP code (previously always returned StatusOk → HTTP 200). */
    ret = stream_info.err_info.code;
  }
  return ret;
}

/* The no-handler failure and the async-POST response tail used by the three
 * handlers below (model/load|unload, model/update, model/routing) live in
 * nvds_model_parse.cpp -- nvds_rest_ctl_fail_no_handler /
 * nvds_rest_ctl_finish_async_response, declared in nvds_parse.h. They are that
 * endpoint group's error vocabulary, not HTTP transport, so they sit beside
 * model_fail / route_fail and this file stays a dispatcher. */

/* /api/v1/model/load + /api/v1/model/unload share this body; the action is decided
 * by `uri` (carried into model_info->uri, then read by the app/callback). */
static NvDsServerStatusCode
handleModelReq (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerModelInfo * model_ctx, void *ctx) > model_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "post")) {
    NvDsServerModelInfo model_info = { };
    model_info.uri = uri;
    const bool is_load =
        model_info.uri.find ("/model/load") != std::string::npos;

    void *custom_ctx = NULL;

    if (nvds_rest_model_parse (in, &model_info)) {
      if (model_cb) {
        model_cb (&model_info, &custom_ctx);
      } else {
        /* a valid request with NO backend attached is a server-side failure,
         * never a silent 200 -- the zero-initialized info would otherwise
         * read as success */
        nvds_rest_ctl_fail_no_handler (model_info.err_info, model_info.model_log,
            "model request");
        model_info.status = is_load ? MODEL_LOAD_FAIL : MODEL_UNLOAD_FAIL;
      }
    }
    /* correlation handle for the ACCEPTED (202) async load/unload, like
     * update/route. The SUCCESS enums are 0, so a zero-initialized info from
     * a parse failure would look "successful" -- gate on the 202 too, so a
     * rejected body never echoes a handle. */
    /* load is admitted then warms asynchronously -> "accepted"; unload executes on
     * this thread, so by the time we answer the version is gone -> "unloaded". */
    ret = nvds_rest_ctl_finish_async_response (response, model_info.err_info,
        model_info.model_log, model_info.name.c_str (),
        model_info.version.c_str (), is_load ? "accepted" : "unloaded");
  }
  return ret;
}

NvDsServerStatusCode
handleModelLoad (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerModelInfo * model_ctx, void *ctx) > model_cb,
    std::string uri)
{
  return handleModelReq (req_info, in, response, conn, model_cb, uri);
}

NvDsServerStatusCode
handleModelUnload (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerModelInfo * model_ctx, void *ctx) > model_cb,
    std::string uri)
{
  return handleModelReq (req_info, in, response, conn, model_cb, uri);
}

/* /api/v1/model/update: IN-PLACE checkpoint transition on the live instance
 * group (same network, new weights, NEW version; from_version = CAS guard).
 * Model plane only -- never routes streams (that is /api/v1/model/routing). */
NvDsServerStatusCode
handleModelUpdate (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerModelInfo * model_ctx, void *ctx) > model_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "post")) {
    NvDsServerModelInfo model_info = { };
    model_info.uri = uri;

    void *custom_ctx = NULL;

    if (nvds_rest_model_update_parse (in, &model_info)) {
      if (model_cb) {
        model_cb (&model_info, &custom_ctx);
      } else {
        nvds_rest_ctl_fail_no_handler (model_info.err_info, model_info.model_log,
            "model/update");
        model_info.status = MODEL_UPDATE_FAIL;
      }
    }
    /* update is admitted here and confirmed later by nvinfer -> "accepted". */
    ret = nvds_rest_ctl_finish_async_response (response, model_info.err_info,
        model_info.model_log, model_info.name.c_str (),
        model_info.version.c_str (), "accepted");
  }
  return ret;
}

/* /api/v1/model/routing: the ENTIRE routing plane, one declarative document
 * (routes[] + default{}). Atomic admission -- the parser and the callback
 * validate the whole request and reject it whole on any invalid part; only
 * then does execution start (per-route results reported by the consumer).
 *
 * GET on the same uri returns a READ-ONLY SNAPSHOT of that plane (routes[] +
 * default{} + routing_revision). It reuses the POST's vocabulary so one mental
 * model covers both verbs, but it is NOT a POST body: the read must express
 * states the write rejects (a stream with no model, an absent shadow), so it
 * carries read-only fields (state/origin/pending) the parser would refuse.
 * Delegates to handleGetRequest, which owns the GET plumbing for every
 * endpoint. */
NvDsServerStatusCode
handleModelRouting (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerRouteInfo * route_ctx, void *ctx) > route_cb,
    std::function < void (NvDsServerGetRequestInfo * get_request_ctx, void *ctx) > get_request_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {
    /* before this existed a GET here fell through to `return ret` with an
     * untouched body -- a silent 200/null. */
    return handleGetRequest (req_info, in, response, conn, get_request_cb, uri);
  }

  if (iequals (request_method, "post")) {
    NvDsServerRouteInfo route_info = { };
    route_info.uri = uri;

    void *custom_ctx = NULL;

    if (nvds_rest_model_routing_parse (in, &route_info)) {
      if (route_cb) {
        route_cb (&route_info, &custom_ctx);
      } else {
        nvds_rest_ctl_fail_no_handler (route_info.err_info, route_info.route_log,
            "model/routing");
        route_info.status = MODEL_ROUTING_FAIL;
      }
    }
    /* "applying", not "accepted": the routing verdict is returned synchronously
     * but the routes are applied on the main loop afterwards, so at this instant
     * the change is admitted and in progress. (This is also why the contract's
     * optional routing_revision is NOT emitted here -- the revision has not
     * bumped yet, and the pre-apply value would be stale the moment a client fed
     * it back as if_revision.) */
    ret = nvds_rest_ctl_finish_async_response (response, route_info.err_info,
        route_info.route_log, nullptr, nullptr, "applying");
    return ret;
  }

  /* Anything that is neither GET nor POST: 405, not the silent 200 that falling
   * through to `return ret` produced. Same defect the GET branch above was added
   * to fix -- an untouched body returned with StatusOk -- so a PUT or DELETE here
   * told the client its request had succeeded while nothing ran. The error
   * envelope matches what the POST tail emits, so one client-side parser handles
   * every failure from this uri. */
  response["status"] = std::string ("HTTP/1.1 405 Method Not Allowed");
  response["reason"] = "METHOD_NOT_ALLOWED, model/routing accepts GET and POST";
  {
    Json::Value e;
    e["code"] = "METHOD_NOT_ALLOWED";
    e["message"] = "model/routing accepts GET and POST";
    e["hint"] = "GET reads the routing plane; POST writes it";
    response["error"] = e;
  }
  return NvDsServerStatusCode::StatusMethodNotAllowed;
}

NvDsServerStatusCode
handleGetRequest (const Json::Value & req_info, const Json::Value & in,
    Json::Value & response, struct mg_connection *conn,
    std::function < void (NvDsServerGetRequestInfo * get_request_ctx, void *ctx) > get_request_cb,
    std::string uri)
{
  NvDsServerStatusCode ret = NvDsServerStatusCode::StatusOk;
  const std::string request_api =
      req_info.get ("url", EMPTY_STRING).asString ();
  const std::string request_method =
      req_info.get ("method", UNKNOWN_STRING).asString ();
  const std::string query_string =
      req_info.get ("query", EMPTY_STRING).asString ();

  if (request_api.empty () || request_method == UNKNOWN_STRING) {
    std::cout << "Malformed HTTP request" << std::endl;
    return NvDsServerStatusCode::StatusBadRequest;
  }

  if (iequals (request_method, "get")) {
    NvDsServerGetRequestInfo get_request_info = { };
    NvDsServerResponseInfo res_info = { };
    std::pair < int, std::string > http_err_code(0,"");
    /* carry the query-string (e.g. ?model_name=X) into the handler so GET endpoints
     * can support filtering; downstream handlers parse it off the uri. */
    get_request_info.uri = query_string.empty () ? uri : (uri + "?" + query_string);
    // Parse Accept header to determine response format
    const struct mg_request_info *req_info = mg_get_request_info(conn);
    std::string accept_header = "";
    if (req_info) {
      for (int i = 0; req_info->http_headers[i].name != NULL; i++) {
        if (strcasecmp(req_info->http_headers[i].name, "Accept") == 0) {
          accept_header = req_info->http_headers[i].value;
          break;
        }
      }
    }
    // Set format flags based on Accept header
    get_request_info.is_text = false;
    if (accept_header.find("text/plain") != std::string::npos) {
      get_request_info.is_text = true;
    }

    void *custom_ctx = NULL;
    if (request_api.find ("get-stream-info") != std::string::npos) {
      get_request_info.get_request_flag = GET_LIVE_STREAM_INFO;
    }
    else if (request_api.find ("get-dsready-state") != std::string::npos) {
      get_request_info.get_request_flag = GET_READY_INFO;
    }
    else if (request_api.find ("live") != std::string::npos) {
      get_request_info.get_request_flag = GET_LIVE_INFO;
    }
    else if (request_api.find ("metrics") != std::string::npos) {
      get_request_info.get_request_flag = GET_METRICS_INFO;
    }
    else if (request_api.find ("ready") != std::string::npos) {
      get_request_info.get_request_flag = GET_READY_INFO;
    }
    else if (request_api.find ("startup") != std::string::npos) {
      get_request_info.get_request_flag = GET_STARTUP_INFO;
    }
    else if (request_api.find ("metadata") != std::string::npos) {
      get_request_info.get_request_flag = GET_METADATA_INFO;
    }
    else if (request_api.find ("model/status") != std::string::npos) {
      get_request_info.get_request_flag = GET_MODEL_STATUS_INFO;
    }
    /* Appended, not prepended: "model/routing" is a substring of none of the keys
     * above, so ordering is free and the existing branches stay untouched. */
    else if (request_api.find ("model/routing") != std::string::npos) {
      get_request_info.get_request_flag = GET_MODEL_ROUTING_INFO;
    }
    if (get_request_cb) {
      get_request_cb (&get_request_info, &custom_ctx);
      switch (get_request_info.get_request_flag) {
        case GET_LIVE_STREAM_INFO:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(get_request_info.err_info.code);
          break;
        case GET_LIVE_INFO:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(get_request_info.err_info.code);
          break;
        case GET_READY_INFO:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(get_request_info.err_info.code);
          break;
        case GET_METRICS_INFO:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(get_request_info.err_info.code);
          break;
        case GET_STARTUP_INFO:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(get_request_info.err_info.code);
          break;
        case GET_METADATA_INFO:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(get_request_info.err_info.code);
          break;
        case GET_MODEL_STATUS_INFO:
        case GET_MODEL_ROUTING_INFO:
          http_err_code = NvDsServerStatusCodeToHttpStatusCode(get_request_info.err_info.code);
          /* Failure goes on the WIRE status line, not only in the body, so a client
           * keying off HTTP status cannot read a failed snapshot as a good one.
           *
           * model/status joins model/routing here. It previously answered 200 with
           * the failure only in the body, which made the two model-plane reads
           * disagree about how failure is reported -- and on the read that carries
           * fleet state, `if (resp.ok) use(body)` silently turned a failed query
           * into "no models loaded". The other GETs above keep their body-only
           * behaviour; this is scoped to the two model-plane snapshots. */
          if (get_request_info.err_info.code != NvDsServerStatusCode::StatusOk)
            ret = get_request_info.err_info.code;
          break;
        default:
          break;
      }
    } else {
      /* No GET callback registered: err_info is zero-initialized and StatusOk == 0,
       * so mapping it as-is would answer 200 with an empty body. Fail loudly instead,
       * reusing the POST tail's no-handler vocabulary. Scoped as above. */
      if (get_request_info.get_request_flag == GET_MODEL_ROUTING_INFO) {
        nvds_rest_ctl_fail_no_handler (get_request_info.err_info,
            get_request_info.get_request_log, "model/routing GET");
        get_request_info.status = GET_MODEL_ROUTING_INFO_FAIL;
        ret = get_request_info.err_info.code;
      } else if (get_request_info.get_request_flag == GET_MODEL_STATUS_INFO) {
        nvds_rest_ctl_fail_no_handler (get_request_info.err_info,
            get_request_info.get_request_log, "model/status GET");
        get_request_info.status = GET_MODEL_STATUS_INFO_FAIL;
        ret = get_request_info.err_info.code;
      }
      http_err_code = NvDsServerStatusCodeToHttpStatusCode(get_request_info.err_info.code);
    }
    res_info.status = std::string ("HTTP/1.1 ") + std::to_string (http_err_code.first) +
          " " + http_err_code.second;
    res_info.reason = get_request_info.get_request_log;
    res_info.stream_info = get_request_info.stream_info;

    response["status"] = res_info.status;
    response["reason"] = res_info.reason;

    if ((get_request_info.get_request_flag == GET_MODEL_ROUTING_INFO ||
         get_request_info.get_request_flag == GET_MODEL_STATUS_INFO) &&
        get_request_info.err_info.code != NvDsServerStatusCode::StatusOk) {
      Json::Value e;
      e["code"] = get_request_info.err_info.err_code.empty ()
          ? "MODEL_OPERATION_FAILED" : get_request_info.err_info.err_code;
      e["message"] = res_info.reason;
      if (!get_request_info.err_info.hint.empty ())
        e["hint"] = get_request_info.err_info.hint;
      response["error"] = e;
    }

    if (request_api.find ("get-dsready-state") != std::string::npos) {
      response["health-info"] = res_info.stream_info;
    }
    else if (request_api.find ("get-stream-info") != std::string::npos) {
      if (!get_request_info.is_text) {
        response["stream-info"] = res_info.stream_info;
      } else {
        // Update Prometheus metrics for stream info
        auto prometheus_client = GET_PROMETHEUS();
        if (prometheus_client != nullptr) {
          if (res_info.stream_info.isMember("stream-count")) {
            int stream_count = res_info.stream_info["stream-count"].asInt();
            prometheus_client->updateStreamInfoCount(stream_count);
          }
          // Serialize stream info to Prometheus format
          prometheus::TextSerializer serializer;
          auto stream_info_metrics = prometheus_client->getStreamInfoRegistry()->Collect();
          std::string stream_info_text = serializer.Serialize(stream_info_metrics);
          response["content_type"] = "text/plain; version=0.0.4; charset=utf-8";
          response["data"] = stream_info_text;
        }
      }
    } else if (request_api.find ("model/status") != std::string::npos) {
      /* Success carries the snapshot; failure carries error{} instead. The key is
       * OMITTED rather than set to null on failure -- a null payload is
       * indistinguishable from "the fleet has no models" to anything that reads
       * the body before the status, which is exactly the confusion this endpoint
       * used to invite. */
      if (get_request_info.err_info.code == NvDsServerStatusCode::StatusOk)
        response["model-status"] = res_info.stream_info;
    } else if (request_api.find ("model/routing") != std::string::npos) {
      /* GET on the routing endpoint -- the POST branch is handled earlier, in
       * handleModelRouting, and never reaches here. Same success/failure split as
       * model/status above. */
      if (get_request_info.err_info.code == NvDsServerStatusCode::StatusOk)
        response["routing"] = res_info.stream_info;
    } else if (request_api.find ("metadata") != std::string::npos) {
      response = res_info.stream_info;
    } else if (request_api.find ("metrics") != std::string::npos) {
      int refresh_period_ms = 5000;
      std::string otlp_url = "";
      bool header_found = false;
      if (req_info) {
        for(int i = 0; req_info->http_headers[i].name != NULL; i++)
        {
          if(strcasecmp(req_info->http_headers[i].name, "X-Refresh-Period") == 0)
          {
            refresh_period_ms = atoi(req_info->http_headers[i].value);
            header_found = true;
            std::cout << "Received X-Refresh-Period header: " << refresh_period_ms;
            if (refresh_period_ms == -1) {
              std::cout << " (DISABLE OpenTelemetry)" << std::endl;
            } else {
              std::cout << " milliseconds" << std::endl;
            }
          }
          if(strcasecmp(req_info->http_headers[i].name, "X-OTLP-URL") == 0)
          {
            otlp_url = req_info->http_headers[i].value;
            header_found = true;
            std::cout << "Received X-OTLP-URL header: " << otlp_url << std::endl;
          }
        }
      }
      if (header_found)
      {
        auto otel_client = GET_OPENTELEMETRY(refresh_period_ms, otlp_url, true);
        otel_client->setNvMultiUriSrcbinCreator(custom_ctx);
        if (refresh_period_ms == -1 && otel_client != nullptr) {
          otel_client->shutdown();
        }
      }
      else
      {
        if (!get_request_info.is_text) {
          response["metrics-info"] = res_info.stream_info;
        } else {
          auto prometheus_client = GET_PROMETHEUS();
          if (prometheus_client != nullptr) {
            // Clear old stream metrics to remove metrics from ended streams
            prometheus_client->clearStreamMetrics();
            prometheus_client->updateStreamCount(res_info.stream_info["stream-count"].asInt());
            Json::Value::ArrayIndex stream_count = static_cast<Json::Value::ArrayIndex>(res_info.stream_info["stream-count"].asInt());
            for (Json::Value::ArrayIndex i = 0; i < stream_count; i++) {
              prometheus_client->updateStreamStats(
                res_info.stream_info["stream-stats"][i]["fps"].asDouble(),
                res_info.stream_info["stream-stats"][i]["frame_number"].asInt(),
                res_info.stream_info["stream-stats"][i]["latency_ms"].asDouble(),
                res_info.stream_info["stream-stats"][i]["sensor_id"].asString(),
                res_info.stream_info["stream-stats"][i]["sensor_name"].asString(),
                res_info.stream_info["stream-stats"][i]["source_id"].asInt()
              );
            }
            prometheus_client->updateSystemGpuMemory(res_info.stream_info["system-stats"]["GPU_gb"].asDouble());
            prometheus_client->updateSystemRamMemory(res_info.stream_info["system-stats"]["RAM_gb"].asDouble());
            prometheus_client->updateSystemCpuUtilization(res_info.stream_info["system-stats"]["cpu_util"].asDouble());
            prometheus_client->updateSystemGpuUtilization(res_info.stream_info["system-stats"]["gpu_util"].asDouble());
            // Serialize metrics to Prometheus format
            prometheus::TextSerializer serializer;
            auto metrics = prometheus_client->getMetricsRegistry()->Collect();
            std::string metrics_text = serializer.Serialize(metrics);
            // Set response content type and data
            response["content_type"] = "text/plain; version=0.0.4; charset=utf-8";
            response["data"] = metrics_text;
          }
        }
      }
    }
    else if (request_api.find ("live") != std::string::npos) {
      if (!get_request_info.is_text) {
        response["live-info"] = res_info.stream_info;
      } else {
        auto prometheus_client = GET_PROMETHEUS();
        if (prometheus_client != nullptr) {
          if (res_info.stream_info["ds-liveness"].asString() == "YES") {
            prometheus_client->updateDsLiveness(true);
          } else {
            prometheus_client->updateDsLiveness(false);
          }
        }
        // Serialize live to Prometheus format
        prometheus::TextSerializer serializer;
        auto live = prometheus_client->getLiveRegistry()->Collect();
        std::string live_text = serializer.Serialize(live);
        response["content_type"] = "text/plain; version=0.0.4; charset=utf-8";
        response["data"] = live_text;
      }
    } else if (request_api.find ("ready") != std::string::npos) {
      if (!get_request_info.is_text) {
        response["ready-info"] = res_info.stream_info;
      } else {
        auto prometheus_client = GET_PROMETHEUS();
        if (prometheus_client != nullptr) {
          if (res_info.stream_info["ds-ready"].asString() == "YES") {
            prometheus_client->updateDsReady(true);
          } else {
            prometheus_client->updateDsReady(false);
          }
        }
        // Serialize ready to Prometheus format
        prometheus::TextSerializer serializer;
        auto ready = prometheus_client->getReadyRegistry()->Collect();
        std::string ready_text = serializer.Serialize(ready);
        response["content_type"] = "text/plain; version=0.0.4; charset=utf-8";
        response["data"] = ready_text;
      }
    }
    else {
      if (!get_request_info.is_text) {
        response["startup-info"] = res_info.stream_info;
      } else {
        auto prometheus_client = GET_PROMETHEUS();
        if (prometheus_client != nullptr) {
          if (res_info.stream_info["ds-startup"].asString() == "YES") {
            prometheus_client->updateDsStartup(true);
          } else {
            prometheus_client->updateDsStartup(false);
          }
        }
        // Serialize startup to Prometheus format
        prometheus::TextSerializer serializer;
        auto startup = prometheus_client->getStartupRegistry()->Collect();
        std::string startup_text = serializer.Serialize(startup);
        response["content_type"] = "text/plain; version=0.0.4; charset=utf-8";
        response["data"] = startup_text;
      }
    }
    ret = get_request_info.err_info.code;
  }

  if (iequals (request_method, "post")) {

  }
  return ret;
}

NvDsRestServer *
nvds_rest_server_start (NvDsServerConfig * server_config,
    NvDsServerCallbacks * server_cb, void* custom_ctx)
{
  auto roi_cb = server_cb->roi_cb;
  auto dec_cb = server_cb->dec_cb;
  auto enc_cb = server_cb->enc_cb;
  auto stream_cb = server_cb->stream_cb;
  auto model_cb = server_cb->model_cb;
  auto infer_cb = server_cb->infer_cb;
  auto conv_cb = server_cb->conv_cb;
  auto mux_cb = server_cb->mux_cb;
  auto inferserver_cb = server_cb->inferserver_cb;
  auto nvTracker_cb = server_cb->nvTracker_cb;
  auto osd_cb = server_cb->osd_cb;
  auto appinstance_cb = server_cb->appinstance_cb;
  auto route_cb = server_cb->route_cb;
  auto get_request_cb = server_cb->get_request_cb;
  auto analytics_cb = server_cb->analytics_cb;
  auto text_embedding_cb = server_cb->text_embedding_cb;
  auto image_embedding_cb = server_cb->image_embedding_cb;

  const char *options[] = {
    "listening_ports", server_config->port.c_str (), 0
  };

  std::vector < std::string > cpp_options;
  for (long unsigned int i = 0;
      i < (sizeof (options) / sizeof (options[0]) - 1); i++) {
    cpp_options.push_back (options[i]);
    // std::cout<< "cpp option : "<<cpp_options[i]<<"\n";
  }

  NvDsRestServer *httpServerHandler = NULL;
  try {
    // Code that may throw CivetException
    httpServerHandler = new NvDsRestServer (cpp_options);
  } catch (const CivetException& e) {
    std::cerr << "CivetException caught: " << e.what() << std::endl;
    return NULL;
  }
  std::map < std::string, NvDsRestServer::httpFunction > m_func;
  std::map < std::string, std::string > m_versions;

  /* Add supported uri(s) in the map m_versions
   */
  m_versions.insert ( {
      "/api/v1/stream/add", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/stream/remove", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/model/load", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/model/unload", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/model/update", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/model/routing", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/roi/update", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/dec/drop-frame-interval", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/dec/skip-frames", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/dec/drop-frame-interval", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/dec/low-latency-mode", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/enc/bitrate", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/enc/force-idr", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/enc/force-intra", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/enc/iframe-interval", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/infer/set-interval", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/inferserver/set-interval", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/nvtracker/config-path", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/conv/srccrop", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/conv/destcrop", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/conv/interpolation-method", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/conv/flip-method", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/mux/batched-push-timeout", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/mux/max-latency", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/osd/process-mode", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/app/quit", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/stream/get-stream-info", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/health/get-dsready-state", "v1"}
  );
  m_versions.insert ( {
       "/api/v1/analytics/reload-config", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/generate_text_embeddings", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/generate_image_embeddings", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/metrics", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/live", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/ready", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/startup", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/metadata", "v1"}
  );
  m_versions.insert ( {
      "/api/v1/model/status", "v1"}
  );

  /* Health check endpoint for application startup state */
  m_func["/startup"] =
    [get_request_cb] (const Json::Value & req_info, const Json::Value & in, Json::Value & out, struct mg_connection * conn) {
      return handleGetRequest (req_info, in, out, conn, get_request_cb, "/startup");
    };
  /* Health check endpoint for application readiness */
  m_func["/ready"] =
    [get_request_cb] (const Json::Value & req_info, const Json::Value & in, Json::Value & out, struct mg_connection * conn) {
      return handleGetRequest (req_info, in, out, conn, get_request_cb, "/ready");
    };
  /* Health check endpoint for application liveness */
  m_func["/live"] =
    [get_request_cb] (const Json::Value & req_info, const Json::Value & in, Json::Value & out, struct mg_connection * conn) {
      return handleGetRequest (req_info, in, out, conn, get_request_cb, "/live");
    };
  /* Versioned health check endpoints */
  m_func["/api/v1/startup"] =
    [get_request_cb] (const Json::Value & req_info, const Json::Value & in, Json::Value & out, struct mg_connection * conn) {
      return handleGetRequest (req_info, in, out, conn, get_request_cb, "/api/v1/startup");
    };
  m_func["/api/v1/ready"] =
    [get_request_cb] (const Json::Value & req_info, const Json::Value & in, Json::Value & out, struct mg_connection * conn) {
      return handleGetRequest (req_info, in, out, conn, get_request_cb, "/api/v1/ready");
    };
  m_func["/api/v1/live"] =
    [get_request_cb] (const Json::Value & req_info, const Json::Value & in, Json::Value & out, struct mg_connection * conn) {
      return handleGetRequest (req_info, in, out, conn, get_request_cb, "/api/v1/live");
    };
  /* To query the supported REST API version(s) */
  m_func["/version"] =
      [server_cb] (const Json::Value & req_info, const Json::Value & in,
      Json::Value & out, struct mg_connection * conn) {
    return VersionInfo (out, conn);
  };

  for (auto itr = m_versions.begin (); itr != m_versions.end (); itr++) {
    std::string uri = itr->first;
    if (uri.find ("/stream/add") != std::string::npos) {
      /* Stream Management Specific */
      m_func[uri] =
          [stream_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
        return handleAddStream (req_info, in, out, conn, stream_cb, uri);
      };
    } else if (uri.find ("/stream/remove") != std::string::npos) {
      /* Stream Management Specific */
      m_func[uri] =
          [stream_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
        return handleRemoveStream (req_info, in, out, conn, stream_cb, uri);
      };
    } else if (uri.find ("/model/load") != std::string::npos) {
      /* Model Management Specific */
      m_func[uri] =
          [model_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
        return handleModelLoad (req_info, in, out, conn, model_cb, uri);
      };
    } else if (uri.find ("/model/unload") != std::string::npos) {
      /* Model Management Specific */
      m_func[uri] =
          [model_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
        return handleModelUnload (req_info, in, out, conn, model_cb, uri);
      };
    } else if (uri.find ("/model/update") != std::string::npos) {
      /* Model plane: IN-PLACE checkpoint transition (never routes streams) */
      m_func[uri] =
          [model_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
        return handleModelUpdate (req_info, in, out, conn, model_cb, uri);
      };
    } else if (uri.find ("/model/routing") != std::string::npos) {
      /* Routing plane: POST = declarative routing request (routes[] + default{}),
       * GET = read-only snapshot of the same plane. One uri, two verbs, so the
       * handler needs BOTH callbacks. */
      m_func[uri] =
          [route_cb, get_request_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
        return handleModelRouting (req_info, in, out, conn, route_cb,
            get_request_cb, uri);
      };
    } else if (uri.find ("/stream/get-stream-info") != std::string::npos) {
      /* GET Requests Specific */
      m_func[uri] =
          [get_request_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
        return handleGetRequest (req_info, in, out, conn, get_request_cb, uri);
      };
    }else if (uri.find ("/health/get-dsready-state") != std::string::npos) {
      /* GET Requests Specific */
      m_func[uri] =
          [get_request_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
        return handleGetRequest (req_info, in, out, conn, get_request_cb, uri);
      };
    }  else if (uri.find ("/metrics") != std::string::npos) {
      /* Monitor Specific */
      m_func[uri] =
          [get_request_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleGetRequest (req_info, in, out, conn, get_request_cb, uri);
      };
    } else if (uri.find ("/metadata") != std::string::npos) {
      /* Metadata Specific */
      m_func[uri] =
          [get_request_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleGetRequest (req_info, in, out, conn, get_request_cb, uri);
      };
    } else if (uri.find ("/model/status") != std::string::npos) {
      /* Model pool status (GET) */
      m_func[uri] =
          [get_request_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleGetRequest (req_info, in, out, conn, get_request_cb, uri);
      };
    } else if (uri.find ("/roi/update") != std::string::npos) {
      /* Pre-Process Specific */
      m_func[uri] =
          [roi_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleUpdateROI (req_info, in, out, conn, roi_cb, uri);
      };
    }
    else if (uri.find ("/dec/drop-frame-interval") != std::string::npos) {
      /* Decoder Specific */
      m_func[uri] =
          [dec_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleDecReq (req_info, in, out, conn, dec_cb, uri);
      };
    } else if (uri.find ("/dec/skip-frames") != std::string::npos) {
      /* Decoder Specific */
      m_func[uri] =
          [dec_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleDecReq (req_info, in, out, conn, dec_cb, uri);
      };
    } else if (uri.find ("/dec/low-latency-mode") != std::string::npos) {
      /* Decoder Specific */
      m_func[uri] =
          [dec_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleDecReq (req_info, in, out, conn, dec_cb, uri);
      };
    }
    else if (uri.find ("/enc/bitrate") != std::string::npos) {
      /* Encoder Specific */
      m_func[uri] =
          [enc_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleEncReq (req_info, in, out, conn, enc_cb, uri);
      };
    } else if (uri.find ("/enc/force-idr") != std::string::npos) {
      /* Encoder Specific */
      m_func[uri] =
          [enc_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleEncReq (req_info, in, out, conn, enc_cb, uri);
      };
    } else if (uri.find ("/enc/force-intra") != std::string::npos) {
      /* Encoder Specific */
      m_func[uri] =
          [enc_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleEncReq (req_info, in, out, conn, enc_cb, uri);
      };
    } else if (uri.find ("/enc/iframe-interval") != std::string::npos) {
      /* Encoder Specific */
      m_func[uri] =
          [enc_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleEncReq (req_info, in, out, conn, enc_cb, uri);
      };
    }
    else if (uri.find ("/infer/set-interval") != std::string::npos) {
      /* Inference Specific */
      m_func[uri] =
          [infer_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleInferReq (req_info, in, out, conn, infer_cb, uri);
      };
    } 
    else if (uri.find ("/inferserver/set-interval") != std::string::npos) {
      /* Inference Specific */
      m_func[uri] =
          [inferserver_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
        return handleInferServerReq (req_info, in, out, conn, inferserver_cb,
            uri);
      };
    }
    else if (uri.find ("/nvtracker/config-path") != std::string::npos) 
    {
      /* NvTracker Specific */
      m_func[uri] =
          [nvTracker_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
      return handleNvTrackerReq (req_info, in, out, conn, nvTracker_cb, uri);
      };
    }    
    else if (uri.find ("/conv/destcrop") != std::string::npos) {
      /* video convert Specific */
      m_func[uri] =
          [conv_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleConvReq (req_info, in, out, conn, conv_cb, uri);
      };
    } else if (uri.find ("/conv/srccrop") != std::string::npos) {
      /* video convert Specific */
      m_func[uri] =
          [conv_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleConvReq (req_info, in, out, conn, conv_cb, uri);
      };
    } else if (uri.find ("/conv/interpolation-method") != std::string::npos) {
      /* video convert Specific */
      m_func[uri] =
          [conv_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleConvReq (req_info, in, out, conn, conv_cb, uri);
      };
    } else if (uri.find ("/conv/flip-method") != std::string::npos) {
      /* video convert Specific */
      m_func[uri] =
          [conv_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleConvReq (req_info, in, out, conn, conv_cb, uri);
      };
    }
    else if (uri.find ("/mux/batched-push-timeout") != std::string::npos) {
      /* Mux Specific */
      m_func[uri] =
          [mux_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleMuxReq (req_info, in, out, conn, mux_cb, uri);
      };
    } else if (uri.find ("/mux/max-latency") != std::string::npos) {
      /* Mux Specific */
      m_func[uri] =
          [mux_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleMuxReq (req_info, in, out, conn, mux_cb, uri);
      };
    }
    else if (uri.find ("/osd/process-mode") != std::string::npos) {
      /* Osd Specific */
      m_func[uri] =
          [osd_cb, uri] (const Json::Value & req_info, const Json::Value & in,
          Json::Value & out, struct mg_connection * conn) {
        return handleOsdReq (req_info, in, out, conn, osd_cb, uri);
      };
    }
    else if (uri.find ("/app/quit") != std::string::npos) {
      /* App Instance Specific */
      m_func[uri] =
          [appinstance_cb, uri] (const Json::Value & req_info,
          const Json::Value & in, Json::Value & out,
          struct mg_connection * conn) {
        return handleAppReq (req_info, in, out, conn, appinstance_cb, uri);
      };
    }
    else if (uri.find ("/analytics/reload-config") != std::string::npos) {
    /* Pre-Process Specific */
    m_func[uri] =
        [analytics_cb, uri] (const Json::Value & req_info, const Json::Value & in,
        Json::Value & out, struct mg_connection * conn) {
        return handleUpdateAnalytics (req_info, in, out, conn, analytics_cb, uri);
      };
    }
    else if (uri.find ("/generate_text_embeddings") != std::string::npos) {
    /* Text Embedding Specific */
    m_func[uri] =
        [text_embedding_cb, uri] (const Json::Value & req_info, const Json::Value & in,
        Json::Value & out, struct mg_connection * conn) {
        return handleTextEmbeddingReq (req_info, in, out, conn, text_embedding_cb, uri);
      };
    }
    else if (uri.find ("/generate_image_embeddings") != std::string::npos) {
    /* Image Embedding Specific */
    m_func[uri] =
        [image_embedding_cb, uri] (const Json::Value & req_info, const Json::Value & in,
        Json::Value & out, struct mg_connection * conn) {
        return handleImageEmbeddingReq (req_info, in, out, conn, image_embedding_cb, uri);
      };
    }
  }

  std::map < std::string, NvDsRestServer::httpFunction >::iterator it
      = m_func.begin ();

  while (it != m_func.end ()) {
    httpServerHandler->addHandler (it->first, new RequestHandler (it->first,
            it->second));
    it++;
  }

  for (auto &it: server_cb->custom_cb_endpt){
    auto cb_func = it.second;
    m_func[it.first] =
          [cb_func] (const Json::Value & req_info, const Json::Value & in,
        Json::Value & out, struct mg_connection * conn) {
      return handleCustomReq (req_info, in, out, conn, cb_func);
    };
  }

for (auto it:m_func) {
    RequestHandler *reqHandle = new RequestHandler(it.first, it.second);
    httpServerHandler->requestList[it.first] = static_cast<void*>(reqHandle);
    httpServerHandler->addHandler (it.first, reqHandle);
  }

  std::cout << "Server running at port: " << server_config->port << "\n";
  const char* sdk_disabled = std::getenv("OTEL_SDK_DISABLED");
  const char* rtvi_enabled = std::getenv("RTVI_ENABLE_OTEL");
  const char* export_interval = std::getenv("OTEL_METRIC_EXPORT_INTERVAL");

  // Enable telemetry only if explicitly enabled via environment variables
  bool rtvi_otel_enabled = (rtvi_enabled != nullptr &&
      (std::string(rtvi_enabled) == "true" || std::string(rtvi_enabled) == "1"));
  bool otel_sdk_enabled = (sdk_disabled != nullptr &&
      (std::string(sdk_disabled) == "false" || std::string(sdk_disabled) == "0"));
  if (rtvi_otel_enabled || otel_sdk_enabled) {
    int refresh_period_ms = 60000;
    if (export_interval != nullptr) {
      refresh_period_ms = atoi(export_interval);
      if(refresh_period_ms <= 0) {
        std::cout << "Invalid export interval: " << refresh_period_ms << ", using default 60 seconds" << std::endl;
        refresh_period_ms = 60000;
      }
    }
    auto otel_client = GET_OPENTELEMETRY(refresh_period_ms,"",false);
    otel_client->setNvMultiUriSrcbinCreator(custom_ctx);
  }
  return httpServerHandler;
}
